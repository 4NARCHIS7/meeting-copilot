import Foundation
import Testing

@testable import AgentCore

@Suite struct WireTests {
    @Test func aFrameIsTheChannelThenLittleEndianPCM() {
        let data = Wire.frame(.them, [1, -2, 0x1234][...])
        #expect([UInt8](data) == [1, 0x01, 0x00, 0xFE, 0xFF, 0x34, 0x12])
        #expect(Wire.frame(.me, [][...]) == Data([0]))
    }

    @Test func theStartMessageNamesTheChannels() throws {
        let text = Wire.start(title: "Планёрка", channels: [.me, .them], summarize: false)
        let json = try #require(
            try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
        #expect(json["type"] as? String == "start")
        #expect(json["protocol"] as? Int == 1)
        #expect(json["title"] as? String == "Планёрка")
        #expect(json["channels"] as? [String] == ["me", "them"])
        #expect(json["summarize"] as? Bool == false)
    }

    @Test func serverMessages() {
        #expect(
            ServerMessage.parse(#"{"type":"started","session":"ab12","vad":"silero-v6.3","stt":"whisper-mlx"}"#)
                == .started(session: "ab12", vad: "silero-v6.3", stt: "whisper-mlx"))
        #expect(ServerMessage.parse(#"{"type":"error","message":"no"}"#) == .error("no"))
        let saved = ServerMessage.parse(
            #"{"type":"saved","meeting_id":7,"segments":42,"duration_s":61.5,"stats":{"finals":42,"#
                + #""echoes_dropped":3,"failures":0,"latency_p50_s":1.25,"latency_p95_s":2.5}}"#)
        guard case .saved(let s) = saved else {
            Issue.record("not saved: \(saved)")
            return
        }
        #expect(s.meetingID == 7 && s.segments == 42 && s.durationS == 61.5)
        #expect(s.echoesDropped == 3 && s.latencyP50 == 1.25 && s.latencyP95 == 2.5)
        let empty = ServerMessage.parse(#"{"type":"saved","meeting_id":null,"segments":0,"stats":{}}"#)
        guard case .saved(let nothing) = empty else {
            Issue.record("not saved")
            return
        }
        #expect(nothing.meetingID == nil && nothing.latencyP50 == nil)
        #expect(ServerMessage.parse("not json") == .other("not json"))
    }

    @Test func theMeetingPageIsOnTheSameServer() {
        let server = URL(string: "ws://127.0.0.1:8765/api/live/agent")!
        #expect(meetingPage(server: server, meetingID: 7) == "http://127.0.0.1:8765/#/archive/7")
    }
}

@Suite struct TimelineTests {
    let frame = Wire.frameSamples

    @Test func samplesComeOutInWholeFrames() {
        var t = Timeline()
        #expect(t.add([Int16](repeating: 1, count: frame - 1), at: 0).isEmpty)
        let frames = t.add([Int16](repeating: 2, count: frame + 10), at: frame - 1)
        #expect(frames.count == 2 && frames.allSatisfy { $0.count == frame })
        #expect(frames[0].first == 1 && frames[0].last == 2)
        #expect(t.sent == 2 * frame)
        #expect(t.flush()?.count == 9)
        #expect(t.flush() == nil)
    }

    @Test func aChannelThatStartsLaterIsPaddedWithSilence() {
        var t = Timeline()
        // Its first buffer belongs 0.3 s into the call.
        let frames = t.add([Int16](repeating: 5, count: frame), at: 4_800)
        let all = frames.flatMap { $0 }
        #expect(all.count == 4_800 + frame)
        #expect(all.prefix(4_800).allSatisfy { $0 == 0 } && all[4_800] == 5)
    }

    @Test func aGapIsFilledButJitterIsNot() {
        var t = Timeline()
        var all: [Int16] = []
        all += t.add([Int16](repeating: 1, count: 1_000), at: 0).flatMap { $0 }
        // 20 ms late: jitter, the samples just follow.
        all += t.add([Int16](repeating: 2, count: 1_000), at: 1_320).flatMap { $0 }
        // 200 ms missing: filled with silence, the clock stays right.
        all += t.add([Int16](repeating: 3, count: 1_600), at: 2_000 + 3_200).flatMap { $0 }
        all += Array(t.flush() ?? [])
        #expect(all.count == 2_000 + 3_200 + 1_600)
        #expect(all[1_999] == 2 && all[2_000] == 0 && all[5_199] == 0 && all[5_200] == 3)
    }

    @Test func aBrokenTimestampIsNotFilledWithHoursOfSilence() {
        var t = Timeline()
        _ = t.add([1], at: 0)
        let frames = t.add([Int16](repeating: 4, count: frame), at: 16_000 * 3_600)
        #expect(frames.flatMap { $0 }.count == frame)  // the samples just follow
    }
}

@Suite struct OptionsTests {
    @Test func defaults() throws {
        let o = try Options.parse([])
        #expect(o.server.absoluteString == "ws://127.0.0.1:8765/api/live/agent")
        #expect(o.channels == [.me, .them] && o.summarize && o.title.isEmpty)
    }

    @Test func flags() throws {
        let o = try Options.parse(
            ["--title", "Созвон", "--no-mic", "--no-summary", "--server", "ws://localhost:9000/api/live/agent"])
        #expect(o.title == "Созвон" && o.channels == [.them] && !o.summarize)
        #expect(o.server.port == 9000 && !o.check)
        #expect(try Options.parse(["--check"]).check)
    }

    @Test func mistakes() {
        #expect(throws: Options.ParseError.help) { try Options.parse(["--help"]) }
        #expect(throws: Options.ParseError.missingValue("--title")) { try Options.parse(["--title"]) }
        #expect(throws: Options.ParseError.unknown("--loud")) { try Options.parse(["--loud"]) }
        #expect(throws: Options.ParseError.badServer("http://x")) {
            try Options.parse(["--server", "http://x"])
        }
        #expect(throws: Options.ParseError.nothingToRecord) {
            try Options.parse(["--no-mic", "--no-system"])
        }
    }
}

@Suite struct LevelMeterTests {
    @Test func loudnessInDecibels() throws {
        var m = LevelMeter()
        let before = m.take()
        m.add([Int16](repeating: 16_384, count: 100))  // half scale: about -6 dBFS
        let taken = m.take()
        let after = m.take()  // starts over
        #expect(before == nil && after == nil)
        let db = try #require(taken)
        #expect(abs(db + 6.02) < 0.1)
        #expect(LevelMeter.bar(0) == "[##########]" && LevelMeter.bar(-60) == "[..........]")
    }

    @Test func appRoutesMatchServerOrigin() throws {
        let server = try #require(URL(string: "ws://127.0.0.1:8765/api/live/agent"))
        #expect(homePage(server: server) == "http://127.0.0.1:8765/")
        #expect(askPage(server: server) == "http://127.0.0.1:8765/#/ask")
        #expect(livePage(server: server) == "http://127.0.0.1:8765/#/live")
        #expect(archivePage(server: server) == "http://127.0.0.1:8765/#/archive")
        #expect(kbPage(server: server) == "http://127.0.0.1:8765/#/kb")
        #expect(meetingPage(server: server, meetingID: 42) == "http://127.0.0.1:8765/#/archive/42")
    }
}
