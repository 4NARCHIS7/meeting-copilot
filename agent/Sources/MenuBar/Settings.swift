// Where the server is and where the project lives. Both have defaults that fit a Mac where
// the app was built from a clone of the repository; `defaults write` changes them.
import AgentCore
import Foundation

enum Settings {
    static let bundleID = "io.github.4narchis7.meeting-copilot"

    /// The agent endpoint, as `mc-agent --server`:
    /// `defaults write io.github.4narchis7.meeting-copilot server ws://127.0.0.1:PORT/api/live/agent`.
    static var server: URL {
        if let text = UserDefaults.standard.string(forKey: "server"), let url = URL(string: text),
            ["ws", "wss"].contains(url.scheme ?? ""), url.host != nil
        {
            return url
        }
        return URL(string: Wire.defaultServer)!
    }

    /// The clone of the repository the server is started from (`uv run mc serve` there).
    /// `make-app.sh` writes the one it was run from into the bundle; `defaults write
    /// io.github.4narchis7.meeting-copilot projectFolder /path` points elsewhere. Nil when
    /// neither holds a `pyproject.toml`: then the app does not start the server.
    static var projectFolder: URL? {
        let candidates = [
            UserDefaults.standard.string(forKey: "projectFolder"),
            Bundle.main.object(forInfoDictionaryKey: "MCProjectFolder") as? String,
        ]
        for case let path? in candidates where !path.isEmpty {
            let folder = URL(fileURLWithPath: (path as NSString).expandingTildeInPath, isDirectory: true)
            let project = folder.appendingPathComponent("pyproject.toml")
            if FileManager.default.fileExists(atPath: project.path) { return folder }
        }
        return nil
    }
}
