import SwiftUI
#if os(macOS)
import AppKit
#endif

struct Message: Identifiable {
    let id = UUID()
    let role: String
    var content: String
}

func now() -> Double {
    ProcessInfo.processInfo.systemUptime
}

func modelPath() -> String {
    let name = "Ternary-Bonsai-2-2B-PTQ1_0"
    let local = "\(FileManager.default.currentDirectoryPath)/\(name).gguf"
    var result = NSHomeDirectory() +
        "/huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/\(name).gguf"
    if let bundled = Bundle.main.path(forResource: name, ofType: "gguf") ??
                     Bundle.main.path(forResource: name, ofType: "ggxf") {
        result = bundled
    } else if FileManager.default.fileExists(atPath: local) {
        result = local
    }
    return result
}

func footprintMiB() -> Int {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.stride /
        MemoryLayout<natural_t>.stride)
    let r = withUnsafeMutablePointer(to: &info) { p in
        p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { raw in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), raw,
                      &count)
        }
    }
    return r == KERN_SUCCESS ? Int(info.phys_footprint / 1_048_576) : 0
}

final class Sink {
    let engine: OpaquePointer
    let deliver: (String, Int32) -> Void
    var first = 0.0
    var laid: Int32 = 0

    init(_ engine: OpaquePointer,
         _ deliver: @escaping (String, Int32) -> Void) {
        self.engine = engine
        self.deliver = deliver
    }

    func arrive(_ text: String) {
        let pos = llm_position(engine)
        if first == 0 {
            first = now()
            laid = pos
        }
        deliver(text, pos)
    }
}

@Observable
final class Chat {
    var messages: [Message] = []
    var status = ""
    var log = ""
    var busy = false
    var position: Int32 = 0
    var tokens = 0
    var pp = 0.0
    var tg = 0.0
    let engine: OpaquePointer?

    init() {
        let start = now()
        engine = llm_open(modelPath(), 8192)
        status = engine == nil ? "cannot open \(modelPath())" : line()
        if let i = CommandLine.arguments.firstIndex(of: "--bench") {
            let rest = Array(CommandLine.arguments.dropFirst(i + 1))
            bench(Double(rest.first ?? "") ?? 0,
                  Int32(rest.count > 1 ? rest[1] : "0") ?? 0, now() - start)
        }
    }

    func line() -> String {
        String(format: "ctx %d  tok %d  mem %d MiB  t/s %.0f/%.1f",
               position, tokens, footprintMiB(), pp, tg)
    }

    func bench(_ idle: Double, _ depth: Int32, _ open: Double) {
        busy = true
        if let engine {
            Thread.detachNewThread {
                Thread.sleep(forTimeInterval: idle)
                print(String(format: "bench open %.2f s, footprint %d MiB",
                             open, footprintMiB()))
                let st = llm_bench(engine, depth, 5)
                let heat = ProcessInfo.processInfo.thermalState.rawValue
                print(String(format: "bench done, footprint %d MiB, " +
                                     "thermal %d", footprintMiB(), heat))
                fflush(stdout)
                exit(st)
            }
        }
    }

    func send(_ text: String) {
        if let engine, !busy {
            messages.append(Message(role: "user", content: text))
            let history = messages
            messages.append(Message(role: "assistant", content: ""))
            busy = true
            Thread.detachNewThread { self.reply(engine, history) }
        }
    }

    func reply(_ engine: OpaquePointer, _ history: [Message]) {
        let roles = history.map { message in strdup(message.role) }
        let contents = history.map { message in strdup(message.content) }
        let before = llm_position(engine)
        let start = now()
        let sink = Sink(engine) { text, pos in
            DispatchQueue.main.async {
                self.messages[self.messages.count - 1].content += text
                self.position = pos
                self.tokens += 1
                self.status = self.line()
            }
        }
        var req = llm_reply(
            temperature: 0.7, top_p: 0.8, top_k: 0, presence_penalty: 0,
            frequency_penalty: 0, repetition_penalty: 1, think: false,
            think_soft: 0, think_hard: 0, limit: 2048,
            sink: { ctx, text, len in
                let s = Unmanaged<Sink>.fromOpaque(ctx!).takeUnretainedValue()
                let bytes = UnsafeRawBufferPointer(start: text,
                                                   count: Int(len))
                s.arrive(String(decoding: bytes, as: UTF8.self))
                return true
            },
            context: Unmanaged.passUnretained(sink).toOpaque())
        let made = llm_chat(engine, roles.map { text in UnsafePointer(text) },
                            contents.map { text in UnsafePointer(text) },
                            Int32(history.count), &req)
        let end = now()
        for text in roles + contents { free(text) }
        let fed = sink.laid - 1 - (sink.laid > before ? before : 0)
        DispatchQueue.main.async {
            let reading = sink.first - start
            let writing = end - sink.first
            if reading > 0 { self.pp = Double(fed) / reading }
            if writing > 0 && made > 1 { self.tg = Double(made - 1) / writing }
            self.tokens = Int(max(made, 0))
            self.position = llm_position(engine)
            self.status = made < 0 ? "context full: press New" : self.line()
            self.busy = false
        }
    }

    func restart() {
        if !busy {
            if let engine { llm_reset(engine) }
            messages = []
            tokens = 0
            position = 0
            status = line()
        }
    }
}

struct ContentView: View {
    let chat: Chat
    @State private var input = ""

    var body: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        ForEach(chat.messages) { m in
                            Text(m.content)
                                .textSelection(.enabled)
                                .padding(8)
                                .frame(maxWidth: .infinity,
                                       alignment: .leading)
                                .background(m.role == "user"
                                            ? Color.blue.opacity(0.12)
                                            : Color.gray.opacity(0.12))
                                .clipShape(RoundedRectangle(cornerRadius: 6))
                                .id(m.id)
                        }
                    }
                    .padding()
                }
                .onChange(of: chat.messages.last?.content) { _, _ in
                    if let last = chat.messages.last {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }
            HStack {
                TextField("Message", text: $input, axis: .vertical)
                    .lineLimit(1...5)
                    .onSubmit(send)
                Button("Send", action: send).disabled(chat.busy)
                Button("New") { chat.restart() }.disabled(chat.busy)
            }
            .padding(8)
            Text(chat.status)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .monospacedDigit()
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 12)
                .padding(.bottom, 4)
        }
        #if os(macOS)
        .frame(minWidth: 640, minHeight: 480)
        #endif
    }

    func send() {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        input = ""
        if !text.isEmpty { chat.send(text) }
    }
}

@main
struct Bonsai: App {
    @State private var chat = Chat()

    init() {
        #if os(macOS)
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
        #endif
    }

    var body: some Scene {
        WindowGroup("Bonsai") { ContentView(chat: chat) }
    }
}
