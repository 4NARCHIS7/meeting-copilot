// mc-agent: records a call on this Mac (the call's audio as "собеседник", the microphone
// as "я") and streams it to the local Meeting Copilot server, which transcribes it live
// and saves the text. No audio is written anywhere: frames go to the server and are
// dropped there once transcribed.
import AVFoundation
import AgentCore
import CoreGraphics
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

/// Ctrl+C: the first one ends the call properly, a second one leaves at once.
final class Interrupts: @unchecked Sendable {
    private let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    private var continuation: CheckedContinuation<Void, Never>?
    private var count = 0
    private let lock = NSLock()

    init() {
        signal(SIGINT, SIG_IGN)
        source.setEventHandler { [weak self] in self?.fire() }
        source.resume()
    }

    private func fire() {
        let waiting: CheckedContinuation<Void, Never>? = lock.withLock {
            count += 1
            defer { continuation = nil }
            return continuation
        }
        if lock.withLock({ count }) > 1 {
            fail("\nВыход без ожидания. Сервер всё равно сохранит то, что успел получить.")
            exit(130)
        }
        waiting?.resume()
    }

    func wait() async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let already = lock.withLock { () -> Bool in
                if count > 0 { return true }
                continuation = c
                return false
            }
            if already { c.resume() }
        }
    }
}

func permissions() async -> Bool {
    var ok = true
    if options.microphone {
        if await !AVCaptureDevice.requestAccess(for: .audio) {
            fail(
                """
                Нет доступа к микрофону. Откройте «Системные настройки → Конфиденциальность и \
                безопасность → Микрофон», включите ваш терминал (Terminal, iTerm…), \
                перезапустите его и запустите mc-agent снова. Без микрофона: --no-mic.
                """)
            ok = false
        }
    }
    if !CGPreflightScreenCaptureAccess() {
        CGRequestScreenCaptureAccess()  // shows the system prompt once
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

func describe(_ status: Int) -> String {
    switch status {
    case 403:
        "сервер отказал (403): агент подключается только к своему компьютеру и только к"
            + " серверу в локальном режиме (в демо-режиме приёма звука нет)"
    case 404: "на сервере нет приёма звонков (404): это демо-режим или старая версия"
    case 409: "сервер уже записывает другой звонок (409): сначала остановите его"
    default: "сервер ответил HTTP \(status)"
    }
}

func noConnection(_ link: Link, _ error: Error) -> String {
    if let status = link.refusedStatus { return "Ошибка: \(describe(status))" }
    return "Нет связи с \(options.server.absoluteString): \(error.localizedDescription)"
        + " Запущен ли `uv run mc serve`?"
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
        fail(noConnection(link, error))
        return 1
    }
}

/// The input macOS takes the microphone from: the one chosen in Settings -> Sound -> Input.
func inputLine() -> String {
    guard let device = AVCaptureDevice.default(for: .audio) else {
        return "Микрофон: устройство ввода не найдено"
    }
    return "Микрофон: \(device.localizedName)" + (isBluetooth(device) ? " (Bluetooth)" : "")
}

func isBluetooth(_ device: AVCaptureDevice) -> Bool {
    let transport = UInt32(bitPattern: device.transportType)
    return transport == 0x626C_7565 || transport == 0x626C_6561  // 'blue', 'blea'
}

/// A channel worth a warning: the microphone always hears some noise, so anything but sound
/// means the user's side is lost. The call's audio is silent whenever nothing plays, so only
/// unreadable buffers are a fault there.
func isFault(_ channel: Channel, _ verdict: ChannelHealth.Verdict) -> Bool {
    if channel == .me { return verdict != .sound }
    if case .unreadable = verdict { return true }
    return false
}

func warning(_ channel: Channel, _ verdict: ChannelHealth.Verdict, seconds: Int) -> String {
    let what = channel == .me ? "микрофон («я»)" : "звук звонка («собеседник»)"
    let problem: String
    switch verdict {
    case .nothing: problem = "не присылает звук"
    case .unreadable(let why): problem = "присылает звук, который не читается (\(why))"
    case .silence: problem = "присылает полную тишину (только нули)"
    case .sound: problem = "в порядке"
    }
    var text = "Внимание: \(what) \(problem) уже \(seconds) с, эти реплики не записываются."
    if channel == .me {
        text += "\n\(inputLine()). Выберите другой вход в «Системные настройки → Звук → Вход»"
        text += " и запустите агент снова. Проверка без сервера: mc-agent --test-audio."
        if let device = AVCaptureDevice.default(for: .audio), isBluetooth(device) {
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
    say(inputLine())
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
    say(inputLine())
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

func run() async -> Int32 {
    if options.check { return await check() }
    if options.testAudio { return await testAudio() }
    guard await permissions() else { return 2 }
    let interrupts = Interrupts()
    let link = Link(server: options.server)
    link.open()
    say("Подключаюсь к \(options.server.absoluteString)…")
    do {
        try await link.send(
            Wire.start(title: options.title, channels: options.channels, summarize: options.summarize))
        say("Жду сервер: при первом звонке он загружает модели (до минуты)…")
        switch try await link.receive() {
        case .started(let session, let vad, let stt):
            say("Сессия \(session) (\(stt), \(vad)): транскрипт на вкладке Live.")
        case .error(let message):
            fail("Сервер: \(message)")
            return 1
        default:
            fail("Сервер ответил не по протоколу")
            return 1
        }
    } catch {
        fail(noConnection(link, error))
        return 1
    }

    // Everything the server says from here on: the "saved" at the end, or an error.
    let replies = AsyncStream<ServerMessage> { continuation in
        Task {
            while true {
                do {
                    let message = try await link.receive()
                    continuation.yield(message)
                    if case .saved = message { break }
                } catch {
                    break
                }
            }
            continuation.finish()
        }
    }

    let capture = Capture(
        onFrame: { channel, samples in
            link.send(frame: Wire.frame(channel, samples))
        },
        onStop: { error in
            fail("\nЗахват звука остановился: \(error.localizedDescription)")
            kill(getpid(), SIGINT)
        })
    do {
        try await capture.start(system: options.system, microphone: options.microphone)
    } catch {
        fail("Не удалось начать захват звука: \(error.localizedDescription)")
        link.close()
        return 1
    }
    let names = options.channels.map(\.label).joined(separator: " + ")
    say("Идёт запись (\(names)). Ctrl+C — закончить звонок.")
    if options.microphone { say(inputLine()) }
    // A switch of the default input restarts the capture on the new device. macOS sends a
    // few changes in a row (AirPods connecting switch output and input): one restart, a
    // second after the last of them.
    let restarts = Debouncer(delay: 1)
    let inputs = InputWatch {
        guard options.microphone else { return }
        restarts.call {
            say("\nВход сменился. \(inputLine()). Перезапускаю захват звука…")
            Task {
                do {
                    try await capture.restart()
                    say("Захват звука идёт с нового входа.")
                } catch {
                    fail("Не удалось перезапустить захват звука: \(error.localizedDescription)")
                }
            }
        }
    }

    // Every 10 s: a channel that stopped delivering sound is said at once, not found out
    // after the call; and again when it is back.
    let watch = Task {
        let window = 10
        var earlier = capture.health()
        var faulty: Set<Channel> = []
        while !Task.isCancelled {
            try? await Task.sleep(for: .seconds(window))
            if Task.isCancelled { break }
            let now = capture.health()
            for channel in options.channels {
                let verdict = (now[channel] ?? ChannelHealth()).verdict(since: earlier[channel] ?? ChannelHealth())
                if isFault(channel, verdict), !faulty.contains(channel) {
                    faulty.insert(channel)
                    fail("\n" + warning(channel, verdict, seconds: window))
                } else if !isFault(channel, verdict), faulty.contains(channel) {
                    faulty.remove(channel)
                    say("\n\(channel.label): звук снова идёт.")
                }
            }
            earlier = now
        }
    }

    // A level meter, so it is plain that both channels hear something.
    let meter = Task {
        let started = Date()
        var formatsSeen = 0
        while !Task.isCancelled {
            try? await Task.sleep(for: .seconds(1))
            let levels = capture.levels()
            let formats = capture.health()[.me]?.formats ?? []
            if formats.count > formatsSeen {
                if formatsSeen > 0 { say("\nМикрофон: формат сменился на \(formats.last!)") }
                formatsSeen = formats.count
            }
            let time = Int(Date().timeIntervalSince(started))
            var line = String(format: "\r%02d:%02d", time / 60, time % 60)
            for channel in options.channels {
                line += "  \(channel.label) \(LevelMeter.bar(levels[channel] ?? nil))"
            }
            print(line, terminator: "")
        }
    }

    // Until Ctrl+C, the capture stopping, or the server ending the call (Stop on the web).
    let serverEnded = Task { () -> ServerMessage? in
        for await message in replies {
            if case .error(let text) = message { fail("\nСервер: \(text)") }
            if case .saved = message { return message }
        }
        return nil
    }
    let early = await firstOf(
        {
            await interrupts.wait()
            return nil
        },
        { await serverEnded.value })
    meter.cancel()
    watch.cancel()
    inputs.stop()
    say("")
    let health = capture.health()  // before stopping: a stuck stream must not hide it
    for channel in options.channels {
        say("Канал «\(channel.label)»: \(health[channel]?.report ?? "нет данных")")
    }
    await capture.stop()
    var saved = early
    if saved == nil {
        say("Заканчиваю звонок: сервер дописывает последние фразы…")
        try? await link.send(Wire.stop)
        saved = await serverEnded.value
    } else {
        say("Звонок закончен на сервере (кнопка «Остановить»).")
    }
    link.close()
    if let error = link.sendError { fail("Часть звука не дошла: \(error.localizedDescription)") }

    guard case .saved(let result)? = saved else {
        fail("Связь прервалась до ответа сервера: он сохранит то, что успел получить.")
        return 1
    }
    let seconds = Int(result.durationS)
    say("Сохранено: \(result.segments) фраз, \(seconds / 60) мин \(seconds % 60) с.")
    if let p50 = result.latencyP50, let p95 = result.latencyP95 {
        say(String(format: "Задержка от конца фразы до текста: p50 %.1f с, p95 %.1f с", p50, p95))
    }
    if result.echoesDropped > 0 { say("Эхо динамиков убрано: \(result.echoesDropped) фраз") }
    if result.failures > 0 { say("Не распознались: \(result.failures) фраз") }
    if let id = result.meetingID {
        say("Встреча #\(id): \(meetingPage(server: options.server, meetingID: id))")
    } else {
        say("Речи не было: встреча не сохранена.")
    }
    return 0
}

let code = await run()
exit(code)
