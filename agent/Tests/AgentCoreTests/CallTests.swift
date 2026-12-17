import Foundation
import Testing

@testable import AgentCore

/// A channel's health after ``buffers`` buffers of ``samples``.
func health(_ buffers: Int, _ samples: [Int16], base: ChannelHealth = ChannelHealth()) -> ChannelHealth {
    var h = base
    for _ in 0..<buffers { h.record(format: "16000 Гц, 1 кан., Int16", samples: samples, failure: "пустой буфер") }
    return h
}

@Suite struct ChannelWatchTests {
    @Test func aSilentMicrophoneIsSaidOnceAndItsReturnToo() {
        let speech = health(5, [3, -7, 12])
        var watch = ChannelWatch(channels: [.me, .them], start: [:])
        #expect(watch.check([.me: speech, .them: health(5, [1])]).isEmpty)
        // Ten seconds with nothing from the microphone: one warning, not one per check.
        let first = watch.check([.me: speech, .them: health(9, [1])])
        #expect(first == [ChannelWatch.Report(channel: .me, change: .fault(.nothing))])
        #expect(watch.check([.me: speech, .them: health(12, [1])]).isEmpty)
        // Sound again.
        let back = watch.check([.me: health(2, [5], base: speech), .them: health(14, [1])])
        #expect(back == [ChannelWatch.Report(channel: .me, change: .recovered)])
    }

    @Test func pureZerosFromTheMicrophoneAreAFault() {
        var watch = ChannelWatch(channels: [.me])
        let zeros = watch.check([.me: health(4, [0, 0, 0])])
        #expect(zeros == [ChannelWatch.Report(channel: .me, change: .fault(.silence))])
    }

    /// The call's audio is silent whenever nothing plays: only unreadable buffers count.
    @Test func theCallsAudioMayBeSilent() {
        #expect(!ChannelWatch.isFault(.them, .silence) && !ChannelWatch.isFault(.them, .nothing))
        #expect(ChannelWatch.isFault(.them, .unreadable("пустой буфер")))
        #expect(ChannelWatch.isFault(.me, .silence) && !ChannelWatch.isFault(.me, .sound))
        var watch = ChannelWatch(channels: [.them])
        let unreadable = watch.check([.them: health(3, [])])
        #expect(unreadable == [ChannelWatch.Report(channel: .them, change: .fault(.unreadable("пустой буфер")))])
    }
}

@Suite struct WordingTests {
    @Test func russianCounts() {
        #expect(Wording.count(1, "фраза", "фразы", "фраз") == "1 фраза")
        #expect(Wording.count(3, "фраза", "фразы", "фраз") == "3 фразы")
        #expect(Wording.count(11, "фраза", "фразы", "фраз") == "11 фраз")
        #expect(Wording.count(21, "фраза", "фразы", "фраз") == "21 фраза")
        #expect(Wording.count(14, "фраза", "фразы", "фраз") == "14 фраз")
        #expect(Wording.count(0, "фраза", "фразы", "фраз") == "0 фраз")
    }

    @Test func theCallsClock() {
        #expect(Wording.clock(0) == "00:00" && Wording.clock(192) == "03:12")
        #expect(Wording.clock(3_725) == "1:02:05" && Wording.clock(-4) == "00:00")
    }

    @Test func aSavedCall() {
        let saved = ServerMessage.Saved(
            meetingID: 7, segments: 42, durationS: 185.4, finals: 42, echoesDropped: 3, failures: 1,
            latencyP50: 0.84, latencyP95: 1.5)
        #expect(
            Wording.saved(saved) == [
                "Сохранено: 42 фразы, 3 мин 5 с.",
                "Задержка от конца фразы до текста: p50 0.8 с, p95 1.5 с",
                "Эхо динамиков убрано: 3 фразы",
                "Не распознались: 1 фраза",
            ])
    }

    @Test func aFault() {
        #expect(
            Wording.fault(.me, .silence, seconds: 10)
                == "микрофон («я») присылает полную тишину (только нули) уже 10 с, эти реплики не записываются.")
    }

    @Test func theServersPages() {
        let server = URL(string: "ws://127.0.0.1:9000/api/live/agent")!
        #expect(livePage(server: server) == "http://127.0.0.1:9000/#/live")
        #expect(healthCheck(server: server) == "http://127.0.0.1:9000/healthz")
        #expect(meetingPage(server: server, meetingID: 3) == "http://127.0.0.1:9000/#/archive/3")
        let secure = URL(string: "wss://example.org/api/live/agent")!
        #expect(healthCheck(server: secure) == "https://example.org/healthz")
    }

    @Test func theServerIsStartedInTheEnvironmentAsItIsOrSetUpWithTheDefaultEngine() {
        #expect(serverCommand(environmentReady: true) == ["run", "--no-sync", "mc", "serve"])
        #expect(
            serverCommand(environmentReady: false)
                == ["run", "--extra", "gigaam", "--extra", "ocr", "mc", "serve"])
    }

    @Test func aLevelMetersFill() {
        #expect(LevelMeter.fraction(nil) == 0 && LevelMeter.fraction(-90) == 0)
        #expect(LevelMeter.fraction(-30) == 0.5 && LevelMeter.fraction(3) == 1)
    }
}

@Suite struct MenuModelTests {
    let t0 = Date(timeIntervalSince1970: 1_000_000)
    let saved = ServerMessage.Saved(
        meetingID: 12, segments: 2, durationS: 61, finals: 2, echoesDropped: 0, failures: 0,
        latencyP50: nil, latencyP95: nil)

    @Test func aCallFromStartToSave() {
        var m = MenuModel()
        #expect(m.status(at: t0) == "Готов к звонку" && m.button == "Начать звонок" && !m.isBusy)
        #expect(m.symbol == "waveform" && m.menuBarText(at: t0) == nil)

        m.begin()
        #expect(m.isBusy && m.button == "Отменить" && m.canPress)
        m.apply(.connecting(server: URL(string: Wire.defaultServer)!), at: t0)
        m.apply(.waitingForServer, at: t0)
        #expect(m.phase == .loadingModels && m.symbol == "hourglass")
        m.apply(.started(session: "ab12", stt: "whisper-mlx", vad: "silero"), at: t0)
        m.apply(.recording(channels: [.me, .them]), at: t0)
        let later = t0.addingTimeInterval(192)
        #expect(m.status(at: later) == "Идёт запись · 03:12")
        #expect(m.menuBarText(at: later) == "03:12" && m.button == "Закончить звонок")
        #expect(m.symbol == "record.circle.fill" && m.isRecording)

        m.apply(.ending(byServer: false, reports: [:]), at: later)
        #expect(m.button == "Сохраняю…" && !m.canPress && m.isBusy)

        m.finish(.saved(saved, lostAudio: nil))
        #expect(!m.isBusy && m.meetingID == 12 && m.problem == nil)
        #expect(m.result == ["Сохранено: 2 фразы, 1 мин 1 с."])
    }

    @Test func aSilentMicrophoneShowsAndGoes() {
        var m = MenuModel()
        m.begin()
        m.apply(.recording(channels: [.me, .them]), at: t0)
        m.apply(.fault(.me, .nothing, seconds: 10), at: t0, input: "Микрофон: AirPods (Bluetooth)")
        #expect(m.symbol == "exclamationmark.triangle.fill")
        #expect(
            m.faultList == [
                "Микрофон («я») не присылает звук уже 10 с, эти реплики не записываются."
                    + " Микрофон: AirPods (Bluetooth). Выберите другой вход в «Системные настройки → Звук → Вход»."
            ])
        m.apply(.recovered(.me), at: t0)
        #expect(m.faultList.isEmpty && m.note == "«я»: звук снова идёт.")
    }

    @Test func stopOnTheWeb() {
        var m = MenuModel()
        m.begin()
        m.apply(.recording(channels: [.them]), at: t0)
        m.apply(.ending(byServer: true, reports: [.them: "10 буф."]), at: t0)
        #expect(m.note == "Звонок закончен на сервере (кнопка «Остановить»).")
        m.finish(.saved(ServerMessage.Saved(
            meetingID: nil, segments: 0, durationS: 4, finals: 0, echoesDropped: 0, failures: 0,
            latencyP50: nil, latencyP95: nil), lostAudio: nil))
        #expect(m.meetingID == nil && m.result.last == Wording.nothingSaved)
    }

    @Test func theServerIsStartedFirst() {
        var m = MenuModel()
        m.begin()
        m.startingServer()
        #expect(m.phase == .startingServer && m.status(at: t0) == "Запускаю сервер…")
        m.serverStarted()
        #expect(m.phase == .connecting)
    }

    @Test func aCallThatDidNotStart() {
        var m = MenuModel()
        m.begin()
        m.finish(.failed("Ошибка: сервер уже записывает другой звонок (409): сначала остановите его"))
        #expect(!m.isBusy && m.problem?.contains("409") == true && m.result.isEmpty)

        m.begin()  // a new call clears the last one's problem
        #expect(m.problem == nil)
        m.fail("Нет доступа к микрофону.")
        #expect(!m.isBusy && m.problem == "Нет доступа к микрофону.")

        m.begin()
        m.cancel()
        #expect(m.phase == .idle && m.problem == nil)
        m.startingServer()  // late news of a cancelled start changes nothing
        #expect(m.phase == .idle)
    }

    @Test func theConnectionBroke() {
        var m = MenuModel()
        m.begin()
        m.apply(.recording(channels: [.me]), at: t0)
        m.apply(.captureStopped("The stream was stopped by the system"), at: t0)
        m.apply(.ending(byServer: false, reports: [:]), at: t0)
        m.finish(.lost(lostAudio: "The network connection was lost."))
        #expect(m.problem?.hasPrefix(Wording.connectionLost) == true)
        #expect(m.problem?.hasSuffix("Часть звука не дошла: The network connection was lost.") == true)
    }
}
