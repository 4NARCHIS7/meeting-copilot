# 0013. Speakers: the other side's voices told apart on this Mac, phrase by phrase

- Status: accepted
- Date: 2026-12-22
- Extended by [ADR 0014](0014-speaker-turns.md): a phrase is cut where another person takes over

## Context

A call is two channels, the microphone and the system's sound (ADR 0006), so everyone on the
other side was one «Собеседник». In a call of four that loses who decided and who promised
(issue #6). Telling voices apart has to work while the call goes on, offline, without slowing
the text down, and must not invent people: a transcript with ten speakers for a call of four is
worse than one without.

## Decision

**One vector per phrase.** The live pipeline already cuts the channel into phrases. Each final
phrase of the other side goes through CAM++ (3D-Speaker, trained on VoxCeleb, Apache-2.0; 29 MB
of ONNX on the onnxruntime the project already has) and becomes a vector that describes the
voice. Phrases with alike vectors are one speaker. The microphone is one person, the user, and
is left alone. The file is pinned by address, size and SHA-256 and downloaded once, like the
speech detector's (`pinned.py`); its input, Kaldi's log mel filterbank, is 20 lines of numpy
checked against `kaldi-native-fbank`.

**Likeness is corrected for length.** The first prototype joined phrases whose cosine was over
0.7. That suits a standup of long reports, and in a lively talk of four found 12 to 51 speakers.
The reason is in the numbers: between two phrases of *one* person the cosine is 0.46 when both
last a second and 0.86 when both last over seven, because a short phrase's vector describes its
words as much as its voice. It follows `1 / sqrt((1 + k/a)(1 + k/b))` for lengths `a` and `b`,
k = 1.6 s; between different people it does not depend on the length. So `speakers.py` divides
that factor out, and asks for a likeness that gets closer to 1 the more speech was compared.

**A phrase in which the speaker changes teaches nothing.** Its vector is a mix that resembles
neither person and would become a third one. Before a phrase may start a voice it is compared
with itself: cut in two at every 2.5 s, do both sides sound the same? If not, it goes to the
closest voice and that voice does not learn from it.

**A number is earned.** A voice is numbered after 5 s of speech, so a cough is nobody; and only
when there are two, so a call of two people keeps the plain «Собеседник». Two voices that turn out
to be one person, once more was heard of both, are joined. Both mean that the speaker of an
*earlier* phrase can change: its `segment` event is sent again with the same id
(docs/live-protocol.md), and the rolling summary reads the phrase again.

**The text comes first.** A settled draft (ADR 0006) already gets its vector during the pause that
ends the phrase. If the model fails or could not be downloaded, the phrases come without a
speaker and the Live screen says why. `MC_SPEAKERS=false` turns it off.

**Stored: a number or a name.** `segments.speaker` was there since the first schema. It holds
"1", "2"… or the name the user gives on the meeting's page («Собеседник 2» → «Олег»), which then
is in the transcript, the search, the citations, the export, the summary and the unedited issue
drafts. Giving two voices one name joins them: also the way to repair a person taken for two.
The vectors are never stored. They are biometric data; without them a voice cannot be recognised
in the next call, and that is on purpose.

**Recordings too.** An uploaded file goes through the same code after transcription, with the
engine's phrases, and its one track gives «Спикер 1», «Спикер 2»….

## Measured

`mc bench-speakers`: speech detection, phrases and voices as in a live call, no speech-to-text.
*Wrong* is the share of the speech time credited to somebody else, *at best* the same for perfect
labels: a phrase has one speaker, so people talking over each other always cost something.

| Recordings | Wrong | At best | Voices found |
|---|---|---|---|
| 6 AMI meetings of four, used to choose the constants | 15.3% | 11.4% | 4, 4, 4, 4, 5, 5 |
| 6 other AMI meetings of four, not looked at before | **15.1%** | 10.5% | 4, 4, 4, 5, 6, 9 |
| the same six, the first prototype | 30.5% | 10.5% | 12 and more |
| Russian standup, 5.6 min, a host and seven others | 9.7% | 2.2% | 6 |
| the same standup, the first prototype, its threshold chosen on it | 5.4% | 2.2% | 7 |

AMI: headset mix of the [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0);
ES2011a/b, IS1008a/b, TS3004a and IB4010 for the constants, EN2002a/d, ES2004a, IS1009a and
TS3003a/b for the check. Per meeting the check runs from 5.7% (TS3003b) to 30.3% (EN2002d, where
people talk over each other the most and nine voices were found). In the standup two people are
joined with others: one of them says a single short phrase in the same breath as the host. The
standup's reference was marked up from the text, not by ear.

One person is not split in two: of the phrases that one participant said (39 participants of the
twelve meetings with 30 s of them or more), taken as a call of its own, each gave one voice.

The model takes about 0.02 s of a CPU per second of speech, in the cloud and on a Mac alike. The
standup played into a live call on the Mac (GigaAM, `mc live-feed`), without speakers and with
them: the same text, a phrase after 0.60 s and 0.61 s (median), 3.04 s and 3.28 s (95th
percentile), and six voices again. In the first call after a start the voice model took 1.2 s
longer than its usual pace and the sound was taken in 1.3 s late. The model's first run is now made
when the model is loaded. Measured again on 2026-12-23, first calls after a start: with that run
the sound was at most 0.02 s late in four of four, without it 0.29 s once and 0.01 s in three. The
1.3 s did not come back either way, so its cause is likely but not proven.

## Consequences

- With four people, one phrase in seven or so has the wrong speaker, more when they interrupt each
  other. The words are right all the same. Most of what is left is inside phrases: one phrase, two
  people. ADR 0014 cuts them.
- Speakers have numbers per call. «Собеседник 1» today and tomorrow are different people until named.
- The summary may quote a line before its speaker was known: «Собеседник: …» in a quote matches
  what «Собеседник 2» said, never the other way round (ADR 0003).
- A name replaces «Собеседник 2» in a stored summary; in another case («Собеседнику 2») it is added
  in brackets, as nothing here declines names. A task's own words and quotes stay: they are its key
  (ADR 0010).

## Alternatives

- **Clustering the whole call again at its end.** Tried on the same vectors: no better than the
  phrase-by-phrase result, and the screen would change once more after the call.
- **An offline diarizer** (sherpa-onnx with pyannote segmentation 3.0). On the standup it found all
  eight people with 1.4% wrong, but needs the whole recording, and the audio is not kept.
  Worth another look for uploaded files.
- **Other voice models of that size** (WeSpeaker ResNet34, NeMo TitaNet small). Close to CAM++ on
  the standup; the rule on top mattered far more than the model.
- **The call app's own participants list.** Exact, but a different integration for each app.
