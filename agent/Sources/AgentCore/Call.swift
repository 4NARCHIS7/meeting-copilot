// What a call from this Mac goes through, as the terminal (mc-agent) and the menu bar app
// both show it, and the wording they share. No microphone, screen or network here: the call
// itself runs in AgentMac, this is what it reports.
import Foundation

/// A step of a call, in the order they come.
public enum CallEvent: Equatable, Sendable {
    case connecting(server: URL)
    /// The server got the start; on the first call it loads its models (up to a minute).
    case waitingForServer
    case started(session: String, stt: String, vad: String)
    /// The capture runs: from here on both channels stream to the server.
    case recording(channels: [Channel])
    /// macOS switched the default input; the capture restarts on the new device.
    case inputChanged
    case inputRestarted
    case inputRestartFailed(String)
    case micFormatChanged(String)
    /// A channel delivered no sound for ``seconds``: its phrases are not being recorded.
    case fault(Channel, ChannelHealth.Verdict, seconds: Int)
    case recovered(Channel)
    /// The server reported a problem mid-call; the call goes on.
    case serverError(String)
    /// ScreenCaptureKit stopped the stream; the call ends.
    case captureStopped(String)
    /// The call is ending: by the user, or by Stop on the web (``byServer``). Each channel's
    /// one-line report (``ChannelHealth/report``) for the record.
    case ending(byServer: Bool, reports: [Channel: String])
}

/// How a call ended.
public enum CallEnd: Equatable, Sendable {
    /// The server saved it. ``lostAudio``: why some frames did not reach it, if any did not.
    case saved(ServerMessage.Saved, lostAudio: String?)
    /// The connection broke before the server's answer; it saves what it received.
    case lost(lostAudio: String?)
    /// The call did not start: the text says why.
    case failed(String)
    /// Stopped before the recording began.
    case cancelled
}

/// Every few seconds: which channel stopped delivering sound and which got it back, each
/// said once, not on every check.
public struct ChannelWatch: Sendable {
    public enum Change: Equatable, Sendable {
        case fault(ChannelHealth.Verdict)
        case recovered
    }

    public struct Report: Equatable, Sendable {
        public var channel: Channel
        public var change: Change
    }

    private let channels: [Channel]
    private var earlier: [Channel: ChannelHealth]
    private var faulty: Set<Channel> = []

    public init(channels: [Channel], start: [Channel: ChannelHealth] = [:]) {
        self.channels = channels
        earlier = start
    }

    /// What changed since the last check; ``now`` is each channel's health since the start.
    public mutating func check(_ now: [Channel: ChannelHealth]) -> [Report] {
        var reports: [Report] = []
        for channel in channels {
            let verdict = (now[channel] ?? ChannelHealth()).verdict(
                since: earlier[channel] ?? ChannelHealth())
            let fault = ChannelWatch.isFault(channel, verdict)
            if fault, !faulty.contains(channel) {
                faulty.insert(channel)
                reports.append(Report(channel: channel, change: .fault(verdict)))
            } else if !fault, faulty.contains(channel) {
                faulty.remove(channel)
                reports.append(Report(channel: channel, change: .recovered))
            }
        }
        earlier = now
        return reports
    }

    /// A channel worth a warning: the microphone always hears some noise, so anything but
    /// sound means the user's side is lost. The call's audio is silent whenever nothing
    /// plays, so only unreadable buffers are a fault there.
    public static func isFault(_ channel: Channel, _ verdict: ChannelHealth.Verdict) -> Bool {
        if channel == .me { return verdict != .sound }
        if case .unreadable = verdict { return true }
        return false
    }
}

/// Russian text both front ends show.
public enum Wording {
    /// "микрофон («я») не присылает звук уже 10 с, эти реплики не записываются."
    public static func fault(_ channel: Channel, _ verdict: ChannelHealth.Verdict, seconds: Int) -> String {
        let what = channel == .me ? "микрофон («я»)" : "звук звонка («собеседник»)"
        let problem: String
        switch verdict {
        case .nothing: problem = "не присылает звук"
        case .unreadable(let why): problem = "присылает звук, который не читается (\(why))"
        case .silence: problem = "присылает полную тишину (только нули)"
        case .sound: problem = "в порядке"
        }
        return "\(what) \(problem) уже \(seconds) с, эти реплики не записываются."
    }

    /// What the server reported on a saved call, one line each.
    public static func saved(_ result: ServerMessage.Saved) -> [String] {
        let seconds = Int(result.durationS)
        var lines = [
            "Сохранено: \(count(result.segments, "фраза", "фразы", "фраз")),"
                + " \(seconds / 60) мин \(seconds % 60) с."
        ]
        if let p50 = result.latencyP50, let p95 = result.latencyP95 {
            lines.append(String(format: "Задержка от конца фразы до текста: p50 %.1f с, p95 %.1f с", p50, p95))
        }
        if result.echoesDropped > 0 {
            lines.append("Эхо динамиков убрано: \(count(result.echoesDropped, "фраза", "фразы", "фраз"))")
        }
        if result.failures > 0 {
            lines.append("Не распознались: \(count(result.failures, "фраза", "фразы", "фраз"))")
        }
        return lines
    }

    public static let nothingSaved = "Речи не было: встреча не сохранена."
    public static let connectionLost =
        "Связь прервалась до ответа сервера: он сохранит то, что успел получить."

    /// "1 фраза", "3 фразы", "11 фраз".
    public static func count(_ n: Int, _ one: String, _ few: String, _ many: String) -> String {
        let last = abs(n) % 10
        let lastTwo = abs(n) % 100
        let word: String
        if last == 1 && lastTwo != 11 {
            word = one
        } else if (2...4).contains(last) && !(12...14).contains(lastTwo) {
            word = few
        } else {
            word = many
        }
        return "\(n) \(word)"
    }

    /// "03:12", or "1:03:12" past an hour.
    public static func clock(_ seconds: Int) -> String {
        let s = max(0, seconds)
        if s >= 3_600 { return String(format: "%d:%02d:%02d", s / 3_600, s / 60 % 60, s % 60) }
        return String(format: "%02d:%02d", s / 60, s % 60)
    }
}
