# 0014. A phrase is cut where another person takes over

- Status: accepted
- Date: 2026-12-23

## Context

The other side's voices are told apart phrase by phrase (ADR 0013), and a phrase ends at a pause.
People often answer without one: «…к пятнице успеем?» «Да, если бэкенд отдаст» is one phrase, one
line of the transcript, one label. In the meetings of the AMI corpus that is most of what is left
of the errors: 14.4% of the speech goes to the wrong person, and 9.5% would with perfect labels too,
because a part of the phrase is somebody else's.

## Decision

**pyannote's segmentation model finds the change.** It hears ten seconds at a time and says for
every 17 ms which of up to three people are speaking, not who they are. We use the ONNX export of
`segmentation-3.0` (MIT, 6 MB) on the onnxruntime the project already has, pinned and downloaded
like the voice model. Windows overlap by half and each answers for its middle. Whose voice it is
stays with CAM++ and the rule of ADR 0013: each part is now a phrase of its own for it.

**Few cuts rather than many.** A turn shorter than 0.5 s («угу», a laugh) does not cut a phrase, and
where two people talk at once the surer one has the floor. The cut is in the middle of the gap
between them, then moved by at most 0.2 s to the quietest place near: people who answer at once leave
no gap, and the first version cut «спасибо» in two. Then CAM++ is asked about both sides: if they
sound alike (likeness 0.8 and more), nothing is cut.

**Each part is transcribed by itself.** The speech engines return the text of a phrase without the
times of its words, so there is no telling which word was before the cut. The final of a phrase that
is cut is not transcribed whole, only in parts, so the engine hears each second as often as before.

**On the screen.** While the phrase goes on its draft is one line, as before. Its final keeps that
line's id for the first person's words and adds a line per change. A settled draft (ADR 0006) already
does the cutting during the pause that ends the phrase. Nothing changes in the protocol: more
finals, each with its own id.

**An echo is looked for in the whole phrase.** The microphone hears the loudspeakers without the
cut, so its phrase is compared with all the parts together.

**Without the model phrases stay whole.** If it cannot be downloaded or fails, the voices are told
apart as in ADR 0013.

**Recordings too.** In an uploaded file a segment of the engine is cut the same way and its parts
are transcribed again.

## Measured

`mc bench-speakers`, as in ADR 0013: *wrong* is the share of the speech time credited to somebody
else, *at best* the same with perfect labels on the same phrases.

| Recordings | Whole phrases: wrong, at best | Cut phrases: wrong, at best |
|---|---|---|
| 18 AMI meetings of four, used to choose the constant | 17.6%, 12.6% | 7.4%, 3.3% |
| 16 other AMI meetings, three or four people | 14.4%, 9.5% | **5.4%**, 2.6% |
| Russian standup, 5.6 min, a host and seven others | 9.7%, 2.2% | 10.0%, 1.4% |

All sixteen meetings of the check got better, the worst from 30.3% to 9.5% (EN2002d), the best from
5.7% to 1.6% (TS3003b).

The 0.8 was chosen on the first set, where 0.9 and no check at all give the same error within
0.2 points and more cuts in the middle of one person's words (304 of 2010 cuts with 0.8, 323 of 2076
with 0.9, 453 of 2266 without). The lengths were not tuned. Moving the cuts to a quiet place came last
and costs the labels a little (7.0% and 5.3% without it); it is there for the words.

AMI: headset mix of the [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0), all
parts of ES2011, IS1008, TS3004 and IB40 for choosing, of ES2004, IS1009, TS3003 and EN2002 for the
check; six of these sixteen were already the check of ADR 0013. The model's authors trained it on
AMI among others (its training part, not these meetings), so other rooms may do worse.

The standup gained nothing. People there speak in turn, only two phrases were cut, both rightly, and
the two short parts cut out are left without a speaker: 4 s and 1 s of a new voice are too little for a
number. What is wrong there are two people joined with others.

So a second recording was made of the same standup: 12 pieces of it repeated and put together, 35
replies in all, so that people answer each other without a pause (197 s, 19 changes of speaker). It shows what the
cutting is for, with voices and words of the same meeting, and is no second meeting. 15 of the 19
changes were cut, none was cut needlessly. *Wrong* went from 50% to 22% (at best 35% and 10%).

Both played into a live call on the Mac (GigaAM, `mc live-feed`):

| Recording | WER | A phrase's text after its end, median and 95th percentile |
|---|---|---|
| standup, whole phrases | 9.6% | 0.61 s, 3.27 s |
| standup, cut | 9.8% | 0.61 s, 3.33 s |
| without pauses, whole phrases | 9.1% | 0.61 s, 0.79 s |
| without pauses, cut (two runs) | 10.1% | 0.79 and 0.83 s, 1.06 and 1.10 s |

A phrase of two people comes about 0.2 s later, the others as before: the engine starts once per part,
and the segmentation comes on top. One WER point is four words of 402: «дейли» misheard twice, one
other word, and a «нет» that the reference lacks and that was most likely said. Five of the 15 cuts
were 0.6 to 0.9 s off and gave the first «нет» or the last «всё» to the other person.

## Consequences

- More lines, and shorter ones: a third more in the lively meetings of the check.
- The number of voices is hardly better than before (4 to 7 in the check, 4 to 9 with whole
  phrases): the parts are cleaner but shorter. Similar voices are still joined, and one person may
  still become two or three.
- About 0.04 s more of a CPU per second of the other side's speech, in the cloud: mostly the
  segmentation.
- The words at a cut can suffer: the engine loses the context of the other half, and a short word
  («нет») may stay on the wrong side.

## Alternatives

- **NVIDIA Nemotron 3 Diarization** (streaming, one model for turns and people). With a delay of 1 s it
  gave 3.6% on six of the check meetings, where this gives 5.8%. On the Russian standup it was worse: 13.2%,
  or 25% offline. Worth another look with a second Russian recording.
- **The times of the words from the engine**, one pass over the phrase and the words given out by
  time. It would keep the context at a cut. Not tried: our engine interface has no such times.
- **A stricter threshold for a new voice** instead of cuts. Helps the standup and splits people on AMI.
