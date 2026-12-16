# Recording the deck for LvW-Tape

You play `input.wav` from the Mac onto a cassette, rewind, and record the playback back into
the Mac. Do one take per tape type you have (Type I, II or IV). Each take is about 9 minutes of
tape, so one side of a C60 is enough. Plan on 25 minutes per tape type.

`input.wav` carries the test signal on the left channel and a quiet 3150 Hz tone on the right
channel the whole way through. That tone is how the tape's speed wobble gets measured and undone,
so you will hear a faint whistle on the right side. That's expected.

## What you need

- The deck, with Dolby NR and MPX filter switches set to off.
- A USB audio interface with a stereo line input and a stereo output. The MacBook Air has no line
  input, so the interface is needed for both directions.
- Two stereo RCA cables, or whatever fits the interface: interface out to deck LINE IN (REC), and
  deck LINE OUT (PLAY) to interface in.
- One blank cassette per tape type, rewound to the start.
- This folder on the Mac, and a Terminal open in it (`cd /Volumes/SDrive/ml-lab/lvw-tape/kit`).

## One-time setup on the Mac

1. Open Audio MIDI Setup (in Applications, Utilities). Pick the interface and set both its input
   and output format to 48,000 Hz, 24-bit if offered.
2. In System Settings, Sound: set Output and Input to the interface. Set the output volume to
   100 % and leave it there for every take.
3. In System Settings, Sound: turn alert volume to zero and turn off "Play sound on startup" and
   "Play user interface sound effects". Turn on Do Not Disturb.
4. Turn off any direct monitor or mix knob on the interface. Set the interface input gain to its
   lowest position (line level needs little gain). Don't change it again.
5. Plug the deck into inputs 1 and 2 of the interface (left and right).
6. Find the interface's number: `./capture.sh devices`. You can use the number or the name.
7. Do a test capture: `./capture.sh record test 3` (replace 3 with your interface), play
   anything, press Ctrl-C after 10 seconds, then delete `takes/test.wav`. The first time,
   macOS asks whether Terminal may use the microphone. Allow it. Doing this now keeps the
   prompt from cutting into a real take.

Don't use QuickTime or Voice Memos. They save AAC, which throws away the detail the model needs.
`capture.sh` saves 24-bit WAV.

## Step 1: set the record level (once)

1. Put a tape in, press RECORD + PAUSE so the meters show the input, monitor switch on SOURCE.
2. Run `afplay cal.wav`. It plays a 1 kHz tone for 60 seconds on both channels.
3. Turn the record level knob until both meters read 0 dB. Use the balance knob if the channels
   differ.
4. Mark the knob position with a bit of tape. Use the same position for every tape type. The
   kit sets the −10, −3 and +3 dB levels itself.
5. If the deck has an output level knob, set it once (to maximum, or to where it clicks) and
   leave it there for everything below.

## Step 2: a take without tape (once)

This records the interface and the deck's electronics without the tape, at the same level as
the tape takes. It's the reference that the tape takes get compared against.

1. Stay in RECORD + PAUSE with the monitor on SOURCE and the knob on its mark. The tape doesn't
   move, so nothing gets recorded.
2. Run `./capture.sh source 3`, replacing 3 with your interface. It plays and records at the same
   time for 9 minutes and saves `takes/source.wav`.
3. Stop the deck.

Some decks drop out of pause after a few minutes. If yours does, or has no SOURCE monitor, run
the same command with the interface's output cabled straight to its input instead.

## Step 3: one take per tape type

Do this for each tape type you have. Name the takes `typeI`, `typeII` and `typeIV`.

1. Set the monitor switch to TAPE (on a 3-head deck, SOURCE would play the input back instead of
   the tape). Insert the tape, rewound to the start. Set the deck's tape selector to the type (or leave it on
   auto if the deck reads the cassette's notches). Leave bias fine-tune in the middle, unless your
   deck has auto-calibration, in which case run it and note that you did.
2. Fast-forward about 10 seconds to get past the leader. Reset the counter.
3. Record: press RECORD + PAUSE, then release pause, then run `./capture.sh play`. Wait until it
   ends (about 9 minutes), then stop the deck.
4. Rewind to the counter's zero.
5. Capture: run `./capture.sh record typeII 3` (use the type name and your interface), then press
   PLAY on the deck within 30 seconds. Let it play through the end, including the last three
   clicks. The recording stops by itself after 10 minutes, or press Ctrl-C once the tape has gone
   quiet after the clicks.
6. Write the details in `takes/NOTES.md` (below).

Keep the record level, the output level, the Mac volume and the interface gain the same for
every take.

## Step 4: notes

Create `takes/NOTES.md` with:

```
Deck: brand and model
Interface: brand and model
Date:
Level knob: where it was marked
Bias fine-tune / auto-calibration:

typeI:  tape brand and name, length (C60/C90), new or used
typeII: ...
typeIV: ...
```

Then say it's done. The `takes/` folder is all that's needed.

## If something looks wrong

- The meters barely move on the music: the record level was not set in step 1, or the Mac volume
  isn't at 100 %.
- The capture is silent: the interface number was wrong. Run `./capture.sh devices` again.
- `takes/NAME.wav exists`: the script won't overwrite a take. Rename the old one first.
- Takes don't need to be perfect. If one goes badly, record it again over the same tape.
