// `mc serve` on this Mac: is it up, and if not, start it from the project folder, so a call
// needs no terminal at all. A server this app started stops when the app quits; one
// started in a terminal is never touched.
import AgentCore
import Foundation

enum ServerProblem: Error, CustomStringConvertible {
    case noProject
    case noUV
    case exited(Int32, String)
    case slow

    var description: String {
        switch self {
        case .noProject:
            "Сервер не отвечает, а папка Meeting Copilot не найдена, чтобы запустить его."
                + " Запустите `uv run mc serve` в терминале или укажите папку:"
                + " defaults write \(Settings.bundleID) projectFolder /путь/к/meeting-copilot"
        case .noUV:
            "Сервер не отвечает, а uv не найден, чтобы запустить его."
                + " Установите uv или запустите `uv run mc serve` в терминале."
        case .exited(let code, let tail):
            "Сервер не запустился (код \(code))." + (tail.isEmpty ? "" : " Конец журнала: \(tail)")
                + " Журнал: \(LocalServer.log.path)"
        case .slow:
            "Сервер не ответил за две минуты. Журнал: \(LocalServer.log.path)"
        }
    }
}

@MainActor
final class LocalServer {
    private var process: Process?

    /// ~/Library/Logs/Meeting Copilot/server.log: what the server this app started prints.
    nonisolated static var log: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/Meeting Copilot/server.log")
    }

    /// True while a server this app started is running.
    var isOurs: Bool { process?.isRunning == true }

    /// The health check answers: `mc serve` is up (its models load later, on the first call).
    func isUp() async -> Bool {
        guard let url = URL(string: healthCheck(server: Settings.server)) else { return false }
        var request = URLRequest(url: url)
        request.timeoutInterval = 2
        guard let answer = try? await URLSession.shared.data(for: request) else { return false }
        return (answer.1 as? HTTPURLResponse)?.statusCode == 200
    }

    /// Starts `uv run mc serve` in the project folder unless the server is up already, and
    /// waits until it answers (see ``serverCommand(environmentReady:)`` for how).
    /// Throws ``ServerProblem``, or CancellationError.
    func ensureUp() async throws {
        if await isUp() { return }
        if !isOurs { try launch() }
        // The first `uv run` may install the environment: give it time.
        let deadline = Date().addingTimeInterval(120)
        while Date() < deadline {
            try await Task.sleep(for: .milliseconds(500))
            if await isUp() { return }
            if let process, !process.isRunning {
                self.process = nil
                throw ServerProblem.exited(process.terminationStatus, LocalServer.tail())
            }
        }
        throw ServerProblem.slow
    }

    /// SIGTERM: `uv run` passes it on to `mc serve`, and uvicorn shuts down cleanly on it as
    /// on Ctrl+C. Not SIGINT: uv passes on a single SIGINT only to a child in another
    /// process group (in a terminal, Ctrl+C reaches the whole group anyway), so `mc serve`
    /// would never get it. Waits up to 10 s for the server to finish.
    func stop() async {
        guard let process, process.isRunning else { return }
        process.terminate()
        let deadline = Date().addingTimeInterval(10)
        while process.isRunning, Date() < deadline {
            try? await Task.sleep(for: .milliseconds(100))
        }
        self.process = nil
    }

    private func launch() throws {
        guard let folder = Settings.projectFolder else { throw ServerProblem.noProject }
        guard let uv = LocalServer.findUV() else { throw ServerProblem.noUV }
        let log = LocalServer.log
        try FileManager.default.createDirectory(
            at: log.deletingLastPathComponent(), withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: log.path, contents: nil)  // a fresh log per start
        let output = try FileHandle(forWritingTo: log)

        let process = Process()
        process.executableURL = uv
        let mc = folder.appendingPathComponent(".venv/bin/mc").path
        process.arguments = serverCommand(
            environmentReady: FileManager.default.isExecutableFile(atPath: mc))
        process.currentDirectoryURL = folder  // where its .env is
        // An app gets a bare PATH (/usr/bin:/bin:...): add where uv and Homebrew live.
        var environment = ProcessInfo.processInfo.environment
        let path = [uv.deletingLastPathComponent().path, "/opt/homebrew/bin", "/usr/local/bin"]
        environment["PATH"] = (path + [environment["PATH"] ?? "/usr/bin:/bin"]).joined(separator: ":")
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = output
        process.standardError = output
        try process.run()
        self.process = process
    }

    /// uv where its installers put it, or wherever the login shell finds it.
    private static func findUV() -> URL? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let known = ["\(home)/.local/bin/uv", "\(home)/.cargo/bin/uv", "/opt/homebrew/bin/uv", "/usr/local/bin/uv"]
        if let path = known.first(where: FileManager.default.isExecutableFile(atPath:)) {
            return URL(fileURLWithPath: path)
        }
        let shell = Process()
        shell.executableURL = URL(fileURLWithPath: "/bin/zsh")
        shell.arguments = ["-lc", "command -v uv"]
        let pipe = Pipe()
        shell.standardOutput = pipe
        shell.standardError = FileHandle.nullDevice
        guard (try? shell.run()) != nil else { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        shell.waitUntilExit()
        let path = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard shell.terminationStatus == 0, FileManager.default.isExecutableFile(atPath: path) else {
            return nil
        }
        return URL(fileURLWithPath: path)
    }

    /// The last lines of the log, for the message when the server did not start.
    private static func tail() -> String {
        guard let data = try? Data(contentsOf: log) else { return "" }
        let lines = String(decoding: data, as: UTF8.self).split(separator: "\n").suffix(3)
        return lines.joined(separator: " / ")
    }
}
