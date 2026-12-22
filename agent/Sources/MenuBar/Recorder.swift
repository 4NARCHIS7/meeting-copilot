// The menu's state and its one button: permissions, the server, the call, the levels.
import AgentCore
import AgentMac
import AppKit
import Foundation

/// A System Settings pane to send the user to when a permission is missing.
enum SettingsPane: Equatable {
    case microphone
    case systemAudio

    var url: URL {
        switch self {
        case .microphone:
            URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!
        case .systemAudio:
            URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")!
        }
    }
}

@MainActor
final class Recorder: ObservableObject {
    static let shared = Recorder()

    @Published var title = ""
    @Published private(set) var model = MenuModel()
    /// dBFS per channel, a few times a second while recording.
    @Published private(set) var levels: [Channel: Double?] = [:]
    /// Ticks while a call is under way: the clock in the menu bar follows it.
    @Published private(set) var now = Date()
    /// Set when a permission is missing: the pane that turns it on.
    @Published private(set) var missing: SettingsPane?

    private let server = LocalServer()
    private var serverTask: Task<Void, Error>?
    private var call: Call?
    private var preparing: Task<Void, Never>?
    private var ticker: Timer?

    /// The call's options, chosen in the menu.
    struct Choice {
        var title: String
        var microphone: Bool
        var system: Bool
        var summary: Bool
    }

    /// The one button: start, cancel, or end the call, depending on where it stands.
    func press(_ choice: Choice) {
        switch model.phase {
        case .idle:
            start(choice)
        case .startingServer, .connecting, .loadingModels, .recording:
            if let call {
                call.stop()  // before the recording began, this cancels the call
            } else {
                preparing?.cancel()
                model.cancel()
                stopTicking()
            }
        case .ending:
            break
        }
    }

    private func start(_ choice: Choice) {
        var options = Options()
        options.server = Settings.server
        options.title = choice.title.trimmingCharacters(in: .whitespacesAndNewlines)
        options.microphone = choice.microphone
        options.system = choice.system
        options.summarize = choice.summary
        guard !options.channels.isEmpty else { return }
        model.begin()
        missing = nil
        startTicking()
        preparing = Task {
            guard await permissionsGranted(options), !Task.isCancelled else { return }
            if !(await server.isUp()) {
                guard !Task.isCancelled else { return }
                model.startingServer()
                do {
                    try await ensureServerUp()
                } catch is CancellationError {
                    return
                } catch {
                    fail("\(error)")
                    return
                }
                model.serverStarted()
            }
            guard !Task.isCancelled else { return }
            run(options)
        }
    }

    /// The permissions belong to this app. The microphone's prompt comes once; system audio
    /// has no prompt of its own after the first, and macOS gives it to a running app only
    /// after a restart.
    private func permissionsGranted(_ options: Options) async -> Bool {
        if options.microphone, !(await Permissions.microphone()) {
            missing = .microphone
            fail(
                "Нет доступа к микрофону. Включите Meeting Copilot в «Системные настройки →"
                    + " Конфиденциальность и безопасность → Микрофон». Или выключите «Микрофон» ниже.")
            return false
        }
        if !Permissions.systemAudio() {
            missing = .systemAudio
            fail(
                "Нет доступа к звуку звонка. Включите Meeting Copilot в «Системные настройки →"
                    + " Конфиденциальность и безопасность → Запись экрана и системного звука»"
                    + " и перезапустите приложение. Видео не записывается: macOS даёт системный"
                    + " звук только вместе с этим разрешением.")
            return false
        }
        return true
    }

    private func run(_ options: Options) {
        let call = Call(options: options) { event in
            // On the main queue, in the order they come.
            DispatchQueue.main.async {
                MainActor.assumeIsolated { Recorder.shared.apply(event) }
            }
        }
        self.call = call
        Task {
            let end = await call.run()
            guard self.call === call else { return }
            self.call = nil
            model.finish(end)
            if model.meetingID != nil {
                title = ""  // the next call gets its own default title
            }
            stopTicking()
        }
    }

    /// An event that comes after its call ended (the end overtook it) is dropped.
    private func apply(_ event: CallEvent) {
        guard call != nil, model.isBusy else { return }
        let input: String? =
            switch event {
            case .fault(.me, _, _), .inputChanged: Microphone.line()
            default: nil
            }
        model.apply(event, at: Date(), input: input)
    }

    /// Why the call did not start; nothing if the user cancelled it meanwhile.
    private func fail(_ why: String) {
        guard model.isBusy else { return }
        model.fail(why)
        stopTicking()
    }

    // MARK: Levels and the clock

    private func startTicking() {
        now = Date()
        ticker?.invalidate()
        ticker = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { _ in
            MainActor.assumeIsolated { Recorder.shared.tick() }
        }
    }

    private func tick() {
        now = Date()
        levels = call?.levels() ?? [:]
    }

    private func stopTicking() {
        ticker?.invalidate()
        ticker = nil
        levels = [:]
        now = Date()
    }

    // MARK: Server, pages, settings, quitting

    func isServerUp() async -> Bool {
        await server.isUp()
    }

    /// Starts the local server if needed, coalescing concurrent callers (window + call button).
    func ensureServerUp() async throws {
        if await server.isUp() { return }
        if let existing = serverTask {
            try await existing.value
            return
        }
        let task = Task<Void, Error> { @MainActor in
            defer { self.serverTask = nil }
            try await self.server.ensureUp()
        }
        serverTask = task
        try await task.value
    }

    /// Opens the native app window on the «Звонок» tab.
    func openLive() {
        MainWindowController.shared.show(address: livePage(server: Settings.server))
    }

    /// Opens the native app window on the «Архив» page.
    func openArchive() {
        MainWindowController.shared.show(address: archivePage(server: Settings.server))
    }

    /// Opens the native app window on the «База знаний» tab.
    func openKB() {
        MainWindowController.shared.show(address: kbPage(server: Settings.server))
    }

    /// Opens a saved meeting inside the native app window.
    func openMeeting(_ id: Int) {
        MainWindowController.shared.show(address: meetingPage(server: Settings.server, meetingID: id))
    }

    /// Opens the current server UI in the external browser when explicitly requested.
    func openInBrowser() {
        Task {
            if !(await isServerUp()) { try? await ensureServerUp() }
            if let url = URL(string: livePage(server: Settings.server)) {
                NSWorkspace.shared.open(url)
            }
        }
    }

    func openSettings(_ pane: SettingsPane) {
        NSWorkspace.shared.open(pane.url)
    }

    /// A fresh copy of the app, then this one quits: macOS hands system audio to an app only
    /// at its start.
    func relaunch() {
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.createsNewApplicationInstance = true
        NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: configuration) { _, _ in
            DispatchQueue.main.async { NSApp.terminate(nil) }
        }
    }

    /// A call under way, or a server this app started: quitting has to wait for them.
    var needsTimeToQuit: Bool { model.isBusy || server.isOurs }

    /// Ends the call properly (at most a minute for the server to save it), then stops the
    /// server this app started.
    func shutDown() async {
        if let call {
            call.stop()
            let deadline = Date().addingTimeInterval(60)
            while self.call != nil, Date() < deadline {
                try? await Task.sleep(for: .milliseconds(200))
            }
        } else if model.isBusy {
            preparing?.cancel()
            model.cancel()
        }
        await server.stop()
    }
}
