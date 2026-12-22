// The server's WebSocket protocol (docs/live-protocol.md, "The Mac agent's WebSocket").
import Foundation

public enum Channel: UInt8, CaseIterable, Sendable {
    case me = 0  // the microphone
    case them = 1  // the call's audio (everything the Mac plays)
    case mixed = 2

    public var name: String {
        switch self {
        case .me: "me"
        case .them: "them"
        case .mixed: "mixed"
        }
    }

    public var label: String {
        switch self {
        case .me: "я"
        case .them: "собеседник"
        case .mixed: "звук"
        }
    }
}

public enum Wire {
    public static let protocolVersion = 1
    public static let sampleRate = 16_000
    public static let frameSamples = 1_600  // 100 ms per frame
    public static let clientHeader = "X-MC-Client"
    public static let clientName = "agent"
    public static let defaultServer = "ws://127.0.0.1:8765/api/live/agent"

    /// One binary frame: the channel code, then 16 kHz mono PCM, signed 16-bit little-endian.
    public static func frame(_ channel: Channel, _ samples: ArraySlice<Int16>) -> Data {
        var data = Data(capacity: 1 + 2 * samples.count)
        data.append(channel.rawValue)
        for sample in samples {
            let le = sample.littleEndian
            data.append(UInt8(truncatingIfNeeded: le))
            data.append(UInt8(truncatingIfNeeded: le >> 8))
        }
        return data
    }

    public static func start(title: String, channels: [Channel], summarize: Bool) -> String {
        let message: [String: Any] = [
            "type": "start",
            "protocol": protocolVersion,
            "title": title,
            "channels": channels.map(\.name),
            "summarize": summarize,
        ]
        let data = try! JSONSerialization.data(withJSONObject: message, options: [.sortedKeys])
        return String(decoding: data, as: UTF8.self)
    }

    public static let stop = #"{"type": "stop"}"#
}

/// What the server says.
public enum ServerMessage: Equatable, Sendable {
    case started(session: String, vad: String, stt: String)
    case saved(Saved)
    case error(String)
    case other(String)

    public struct Saved: Equatable, Sendable {
        public var meetingID: Int?
        public var segments: Int
        public var durationS: Double
        public var finals: Int
        public var echoesDropped: Int
        public var failures: Int
        public var latencyP50: Double?
        public var latencyP95: Double?
    }

    public static func parse(_ text: String) -> ServerMessage {
        guard
            let object = try? JSONSerialization.jsonObject(with: Data(text.utf8)),
            let json = object as? [String: Any],
            let type = json["type"] as? String
        else { return .other(text) }
        switch type {
        case "started":
            return .started(
                session: json["session"] as? String ?? "?",
                vad: json["vad"] as? String ?? "?",
                stt: json["stt"] as? String ?? "?")
        case "error":
            return .error(json["message"] as? String ?? "error")
        case "saved":
            let stats = json["stats"] as? [String: Any] ?? [:]
            return .saved(
                Saved(
                    meetingID: json["meeting_id"] as? Int,
                    segments: json["segments"] as? Int ?? 0,
                    durationS: (json["duration_s"] as? NSNumber)?.doubleValue ?? 0,
                    finals: stats["finals"] as? Int ?? 0,
                    echoesDropped: stats["echoes_dropped"] as? Int ?? 0,
                    failures: stats["failures"] as? Int ?? 0,
                    latencyP50: (stats["latency_p50_s"] as? NSNumber)?.doubleValue,
                    latencyP95: (stats["latency_p95_s"] as? NSNumber)?.doubleValue))
        default:
            return .other(type)
        }
    }
}

/// The web page of a meeting on the server the agent talks to.
public func meetingPage(server: URL, meetingID: Int) -> String {
    webAddress(server: server, path: "/", fragment: "/archive/\(meetingID)")
}

/// The «Звонок» tab of the web UI on the server the agent talks to.
public func livePage(server: URL) -> String {
    webAddress(server: server, path: "/", fragment: "/live")
}

/// Where the web UI opens by itself: a question to the archive, or the call that is on.
public func homePage(server: URL) -> String {
    webAddress(server: server, path: "/", fragment: nil)
}

/// The «Вопрос» page of the web UI on the server the agent talks to.
public func askPage(server: URL) -> String {
    webAddress(server: server, path: "/", fragment: "/ask")
}

/// The «Архив» page of the web UI on the server the agent talks to.
public func archivePage(server: URL) -> String {
    webAddress(server: server, path: "/", fragment: "/archive")
}

/// The «База знаний» tab of the web UI on the server the agent talks to.
public func kbPage(server: URL) -> String {
    webAddress(server: server, path: "/", fragment: "/kb")
}

/// The server's health check: answers as soon as `mc serve` is up, before any model loads.
public func healthCheck(server: URL) -> String {
    webAddress(server: server, path: "/healthz", fragment: nil)
}

/// The arguments for `uv` when the menu bar app starts `mc serve` in the project folder.
/// An environment already set up (`.venv/bin/mc` is there) is run as it is: no check
/// against the lockfile, nothing downloaded, whatever extras it was synced with. A fresh
/// clone is set up with the default speech engine (GigaAM, ADR 0009) and Vision OCR, which
/// a bare `uv run` would leave out.
public func serverCommand(environmentReady: Bool) -> [String] {
    environmentReady
        ? ["run", "--no-sync", "mc", "serve"]
        : ["run", "--extra", "gigaam", "--extra", "ocr", "mc", "serve"]
}

/// The agent's ws:// or wss:// address turned into an http:// or https:// one on the same
/// host and port.
private func webAddress(server: URL, path: String, fragment: String?) -> String {
    var parts = URLComponents(url: server, resolvingAgainstBaseURL: false) ?? URLComponents()
    parts.scheme = parts.scheme == "wss" ? "https" : "http"
    parts.path = path
    parts.query = nil
    parts.fragment = fragment
    return parts.string ?? path + (fragment.map { "#" + $0 } ?? "")
}
