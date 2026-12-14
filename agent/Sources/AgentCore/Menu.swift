// What the menu bar app shows for a call. A plain value fed with the call's events, so
// `swift test` covers what the user sees without a menu bar, a microphone or a server.
import Foundation

public struct MenuModel: Equatable, Sendable {
    public enum Phase: Equatable, Sendable {
        case idle
        /// No server answered, so the app starts `uv run mc serve` and waits for it.
        case startingServer
        case connecting
        /// The server loads its models on the first call (up to a minute).
        case loadingModels
        case recording(since: Date)
        /// The server transcribes the last phrases and saves the meeting.
        case ending
    }

    public private(set) var phase: Phase = .idle
    /// Channels that stopped delivering sound, with what to tell the user.
    public private(set) var faults: [Channel: String] = [:]
    /// The latest passing note: the input switched, the server said something.
    public private(set) var note: String?
    /// Why the last call did not start or did not end well.
    public private(set) var problem: String?
    /// The last saved call, a line each, and its meeting in the archive.
    public private(set) var result: [String] = []
    public private(set) var meetingID: Int?

    public init() {}

    /// A call is under way: its options cannot change.
    public var isBusy: Bool { phase != .idle }

    public var isRecording: Bool {
        if case .recording = phase { return true }
        return false
    }

    /// The user pressed start. A new call clears what the last one left.
    public mutating func begin() {
        phase = .connecting
        faults = [:]
        note = nil
        problem = nil
        result = []
        meetingID = nil
    }

    /// No server answered: the app starts one.
    public mutating func startingServer() {
        if phase == .connecting { phase = .startingServer }
    }

    /// The server is up: on to the call.
    public mutating func serverStarted() {
        if phase == .startingServer { phase = .connecting }
    }

    /// The call did not get as far as the server: permissions, the server did not start.
    public mutating func fail(_ why: String) {
        phase = .idle
        problem = why
    }

    /// The user cancelled before the call reached the server.
    public mutating func cancel() {
        phase = .idle
    }

    /// ``input``: the microphone in use, said with a fault of the "я" channel.
    public mutating func apply(_ event: CallEvent, at now: Date, input: String? = nil) {
        switch event {
        case .connecting:
            phase = .connecting
        case .waitingForServer, .started:
            phase = .loadingModels
        case .recording:
            phase = .recording(since: now)
        case .inputChanged:
            note = "Вход сменился" + (input.map { ": \($0)" } ?? "") + ". Перезапускаю захват звука…"
        case .inputRestarted:
            note = "Захват звука идёт с нового входа."
        case .inputRestartFailed(let why):
            note = "Не удалось перезапустить захват звука: \(why)"
        case .micFormatChanged:
            break  // for the terminal and bug reports, not for the menu
        case .fault(let channel, let verdict, let seconds):
            var text = capitalized(Wording.fault(channel, verdict, seconds: seconds))
            if channel == .me {
                if let input { text += " \(input)." }
                text += " Выберите другой вход в «Системные настройки → Звук → Вход»."
            }
            faults[channel] = text
        case .recovered(let channel):
            faults[channel] = nil
            note = "«\(channel.label)»: звук снова идёт."
        case .serverError(let text):
            note = "Сервер: \(text)"
        case .captureStopped(let why):
            problem = "Захват звука остановился: \(why)"
        case .ending(let byServer, _):
            phase = .ending
            faults = [:]
            note = byServer ? "Звонок закончен на сервере (кнопка «Остановить»)." : nil
        }
    }

    public mutating func finish(_ end: CallEnd) {
        phase = .idle
        faults = [:]
        switch end {
        case .saved(let saved, let lostAudio):
            result = Wording.saved(saved)
            if let lostAudio { result.append("Часть звука не дошла: \(lostAudio)") }
            meetingID = saved.meetingID
            if saved.meetingID == nil { result.append(Wording.nothingSaved) }
        case .lost(let lostAudio):
            problem = Wording.connectionLost + (lostAudio.map { " Часть звука не дошла: \($0)" } ?? "")
        case .failed(let why):
            problem = why
        case .cancelled:
            note = nil
        }
    }

    // MARK: What the menu shows

    public func status(at now: Date) -> String {
        switch phase {
        case .idle: "Готов к звонку"
        case .startingServer: "Запускаю сервер…"
        case .connecting: "Подключаюсь к серверу…"
        case .loadingModels: "Сервер готовит модели: при первом звонке до минуты…"
        case .recording(let since): "Идёт запись · " + Wording.clock(Int(now.timeIntervalSince(since)))
        case .ending: "Сервер дописывает последние фразы…"
        }
    }

    public var button: String {
        switch phase {
        case .idle: "Начать звонок"
        case .startingServer, .connecting, .loadingModels: "Отменить"
        case .recording: "Закончить звонок"
        case .ending: "Сохраняю…"
        }
    }

    public var canPress: Bool { phase != .ending }

    /// The SF Symbol in the menu bar.
    public var symbol: String {
        switch phase {
        case .idle: "waveform"
        case .startingServer, .connecting, .loadingModels: "hourglass"
        case .recording: faults.isEmpty ? "record.circle.fill" : "exclamationmark.triangle.fill"
        case .ending: "square.and.arrow.down"
        }
    }

    /// The text next to the symbol: the call's time while it records, nothing otherwise.
    public func menuBarText(at now: Date) -> String? {
        guard case .recording(let since) = phase else { return nil }
        return Wording.clock(Int(now.timeIntervalSince(since)))
    }

    /// The faults in a steady order: «я» first.
    public var faultList: [String] {
        Channel.allCases.compactMap { faults[$0] }
    }

    private func capitalized(_ text: String) -> String {
        text.prefix(1).uppercased() + text.dropFirst()
    }
}
