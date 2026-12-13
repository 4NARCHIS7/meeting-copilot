// mc-agent: records a call on this Mac (the call's audio as "собеседник", the microphone
// as "я") and streams it to the local Meeting Copilot server, which transcribes it live
// and saves the text. No audio is written anywhere: frames go to the server and are
// dropped there once transcribed.
import AgentCore
import AgentMac
import Foundation

setvbuf(stdout, nil, _IONBF, 0)

func say(_ text: String) { print(text) }
func fail(_ text: String) { FileHandle.standardError.write(Data((text + "\n").utf8)) }

let options: Options
do {
    options = try Options.parse(Array(CommandLine.arguments.dropFirst()))
} catch Options.ParseError.help {
    say(Options.usage)
    exit(0)
} catch {
    fail("mc-agent: \(error)")
    exit(2)
}

/// Ctrl+C: the first one ends the call properly, a second one leaves at once. Lives as long
/// as the process (its handler holds it).
final class Interrupts: @unchecked Sendable {
    private let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    private var count = 0  // on the main queue only

    init(onFirst: @escaping @Sendable () -> Void) {
        signal(SIGINT, SIG_IGN)
        source.setEventHandler {
            self.count += 1
            if self.count > 1 {
                fail("\nВыход без ожидания. Сервер всё равно сохранит то, что успел получить.")
                exit(130)
            }
            onFirst()
        }
        source.resume()
    }
}

func permissions() async -> Bool {
    var ok = true
    if options.microphone, await !Permissions.microphone() {
        fail(
            """
            Нет доступа к микрофону. Откройте «Системные настройки → Конфиденциальность и \
            безопасность → Микрофон», включите ваш терминал (Terminal, iTerm…), \
            перезапустите его и запустите mc-agent снова. Без микрофона: --no-mic.
            """)
        ok = false
    }
    if !Permissions.systemAudio() {
        fail(
            """
            Нет доступа к записи системного звука. Откройте «Системные настройки → \
            Конфиденциальность и безопасность → Запись экрана и системного звука», включите \
            ваш терминал, полностью перезапустите его (Cmd+Q) и запустите mc-agent снова.
            (Видео не записывается: macOS выдаёт системный звук только вместе с этим разрешением.)
            """)
        ok = false
    }
    return ok
}

/// --check: the handshake, a call with no audio, the server's answer. Needs no permission.
func check() async -> Int32 {
    let link = Link(server: options.server)
    link.open()
    do {
        try await link.send(
            Wire.start(title: "mc-agent --check", channels: options.channels, summarize: false))
        guard case .started(_, let vad, let stt) = try await link.receive() else {
            fail("Сервер ответил не так, как ожидалось")
            return 1
        }
        try await link.send(Wire.stop)
        guard case .saved = try await link.receive() else {
            fail("Сервер не подтвердил конец звонка")
            return 1
        }
        link.close()
        say("Связь с сервером в порядке (\(stt), \(vad)). Звук не записывался.")
        return 0
    } catch {
        fail(link.problem(error))
        return 1
    }
}

func warning(_ channel: Channel, _ verdict: ChannelHealth.Verdict, seconds: Int) -> String {
    var text = "Внимание: " + Wording.fault(channel, verdict, seconds: seconds)
    if channel == .me {
        text += "\n\(Microphone.line()). Выберите другой вход в «Системные настройки → Звук → Вход»."
        text += " Проверка без сервера: mc-agent --test-audio."
        if Microphone.isBluetooth {
            text += "\nС Bluetooth-гарнитурой (AirPods) помогает встроенный микрофон Mac:"
            text += " наушники при этом остаются для звука."
        }
    }
    return text
}

/// One line of levels a second, for ``seconds`` seconds.
func showLevels(_ seconds: Int, _ channels: [Channel], _ levels: () -> [Channel: Double?]) async {
    for second in 1...seconds {
        try? await Task.sleep(for: .seconds(1))
        let now = levels()
        var line = String(format: "\r%02d:%02d", second / 60, second % 60)
        for channel in channels { line += "  \(channel.label) \(LevelMeter.bar(now[channel] ?? nil))" }
        print(line, terminator: "")
    }
}

/// --test-audio: the sound of this Mac, both ways the microphone can be taken. Nothing is
/// sent or kept; the summary at the end is meant to be pasted into a bug report.
func testAudio() async -> Int32 {
    guard await permissions() else { return 2 }
    let seconds = 6
    say("Проверка звука: ничего не записывается и никуда не отправляется.")
    say(Microphone.line())
    say("\n1/2. Как в звонке (ScreenCaptureKit), \(seconds) с. Скажите что-нибудь…")
    let capture = Capture(
        onFrame: { _, _ in },
        onStop: { error in fail("\nЗахват звука остановился: \(error.localizedDescription)") })
    do {
        try await capture.start(system: options.system, microphone: options.microphone)
    } catch {
        fail("Не удалось начать захват звука: \(error.localizedDescription)")
        return 1
    }
    await showLevels(seconds, options.channels) { capture.levels() }
    await capture.stop()
    let viaStream = capture.health()

    var direct: ChannelHealth?
    var directError: String?
    if options.microphone {
        say("\n\n2/2. Микрофон напрямую (Core Audio), \(seconds) с. Скажите что-нибудь…")
        let tap = MicTap()
        do {
            try tap.start()
            await showLevels(seconds, [.me]) { [.me: tap.level()] }
            tap.stop()
            direct = tap.snapshot()
        } catch {
            directError = "\(error)"
        }
    }

    say("\n\nИтог (его можно скопировать целиком в сообщение об ошибке):")
    say(Microphone.line())
    for channel in options.channels {
        say("  ScreenCaptureKit, \(channel.label): \(viaStream[channel]?.report ?? "нет данных")")
    }
    if let direct { say("  Core Audio, я: \(direct.report)") }
    if let directError { say("  Core Audio, я: не запустился: \(directError)") }

    if options.microphone {
        let stream = viaStream[.me]?.verdict() ?? .nothing
        let plain = direct?.verdict() ?? .nothing
        if stream == .sound {
            say("Микрофон в порядке.")
        } else if plain == .sound {
            say("Микрофон работает напрямую, но не через ScreenCaptureKit: в звонке «я» потеряется.")
        } else {
            say("Микрофон молчит обоими способами: проверьте вход в «Системные настройки → Звук».")
        }
    }
    if options.system {
        switch viaStream[.them]?.verdict() ?? .nothing {
        case .sound: say("Звук звонка слышен.")
        case .unreadable: say("Звук звонка приходит, но не читается.")
        case .nothing, .silence:
            say("Звука звонка не было: включите видео или музыку во время проверки, чтобы проверить и его.")
        }
    }
    return 0
}

/// What the call says, in the terminal: progress on stdout, problems on stderr.
func show(_ event: CallEvent) {
    switch event {
    case .connecting(let server): say("Подключаюсь к \(server.absoluteString)…")
    case .waitingForServer: say("Жду сервер: при первом звонке он загружает модели (до минуты)…")
    case .started(let session, let stt, let vad):
        say("Сессия \(session) (\(stt), \(vad)): транскрипт на вкладке «Звонок».")
    case .recording(let channels):
        say("Идёт запись (\(channels.map(\.label).joined(separator: " + "))). Ctrl+C — закончить звонок.")
        if options.microphone { say(Microphone.line()) }
    case .inputChanged: say("\nВход сменился. \(Microphone.line()). Перезапускаю захват звука…")
    case .inputRestarted: say("Захват звука идёт с нового входа.")
    case .inputRestartFailed(let why): fail("Не удалось перезапустить захват звука: \(why)")
    case .micFormatChanged(let format): say("\nМикрофон: формат сменился на \(format)")
    case .fault(let channel, let verdict, let seconds): fail("\n" + warning(channel, verdict, seconds: seconds))
    case .recovered(let channel): say("\n\(channel.label): звук снова идёт.")
    case .serverError(let text): fail("\nСервер: \(text)")
    case .captureStopped(let why): fail("\nЗахват звука остановился: \(why)")
    case .ending(let byServer, let reports):
        say("")
        for channel in options.channels {
            say("Канал «\(channel.label)»: \(reports[channel] ?? "нет данных")")
        }
        say(
            byServer
                ? "Звонок закончен на сервере (кнопка «Остановить»)."
                : "Заканчиваю звонок: сервер дописывает последние фразы…")
    }
}

func run() async -> Int32 {
    if options.check { return await check() }
    if options.testAudio { return await testAudio() }
    guard await permissions() else { return 2 }
    let call = Call(options: options) { show($0) }
    _ = Interrupts { call.stop() }

    // A level meter, so it is plain that both channels hear something.
    let meter = Task {
        while !Task.isCancelled {
            try? await Task.sleep(for: .seconds(1))
            guard let since = call.recordingSince else { continue }
            let levels = call.levels()
            var line = "\r" + Wording.clock(Int(Date().timeIntervalSince(since)))
            for channel in options.channels {
                line += "  \(channel.label) \(LevelMeter.bar(levels[channel] ?? nil))"
            }
            print(line, terminator: "")
        }
    }
    let end = await call.run()
    meter.cancel()

    switch end {
    case .saved(let result, let lostAudio):
        if let lostAudio { fail("Часть звука не дошла: \(lostAudio)") }
        for line in Wording.saved(result) { say(line) }
        if let id = result.meetingID {
            say("Встреча #\(id): \(meetingPage(server: options.server, meetingID: id))")
        } else {
            say(Wording.nothingSaved)
        }
        return 0
    case .lost(let lostAudio):
        if let lostAudio { fail("Часть звука не дошла: \(lostAudio)") }
        fail(Wording.connectionLost)
        return 1
    case .failed(let why):
        fail(why)
        return 1
    case .cancelled:
        fail("\nЗвонок отменён до начала записи.")
        return 130
    }
}

let code = await run()
exit(code)
