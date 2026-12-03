# The planner: what it can and can't do

Ground Control's brain is a 1.7-billion-parameter language model running on the UNO Q itself, with no cloud and no laptop in the loop. I was honestly surprised how far it got. It started as a model that would type "Hi" and then forget the rest of the command, and two days later it plans every one of my 84 held-out commands correctly (98% from the model alone, 100% with two small pieces of code around it). It's still a small model on a 4 GB board, though, so this page is as much about what it can't do as what it can, and about how much of the "intelligence" is actually ordinary code standing around it.

The model is Qwen3-1.7B with my own LoRA fine-tune (v3b), quantized to 4-bit (Q4_0, about 1 GB). It runs in llama.cpp inside App Lab's model runner with a 2,048-token context. It reads a prompt at about 5 tokens per second and writes at about 2, so a typical command takes about 21 s from send to plan. After the very first boot, the warm-up takes 4 seconds, because the prompt cache is restored from disk.

## What it can do

Every command becomes one JSON plan: a short `think` naming the skills, then up to 8 steps. From simplest to most complex:

1. **Answer without the model.** These never wait on the LLM, even while it's mid-sentence:
   1. `/status` answers in well under a second.
   2. "stop", "stop dancing", "please stop", "cancel" or "that's enough" halts everything in milliseconds.
   3. A new command cancels whatever is still running and starts right away.
   4. "do it again" replays the last plan.
   5. "loop the previous dance twice, faster, on the matrix" replays the last dance with those changes.
   6. Common one-step commands ("show a heart", "what time is it?", "turn right 90 degrees", "dance a waltz") go through a small network of my own instead of the LLM, and are planned in under a millisecond (about 30 ms end to end on the board).
2. **Single actions.** "show a heart", "write HELLO", "drive backwards for 3 seconds", "turn left 90 degrees", "spin around three times". The LED matrix has 24 icons, and anything without an icon ("draw a giraffe") gets written as a word.
3. **Sequences and replies.** "Type Hi on the LED matrix and then send back on topic luca 'I am done'", up to 6 steps in a chain. Messages can carry live values: "what is your yaw? reply on luca" writes `{imu.yaw}`, and the executor fills in the real reading as the message goes out.
4. **Questions it answers with tools, not guesses.** The model picks a tool and copies the inputs, and code produces the facts:
   1. `compute` for exact math and letters ("how many e's in strawberry?").
   2. `lookup` for the time, date, weather and forecast, and what my other App Lab apps do.
   3. `memory` to save, recall and forget things ("remember my name is Luca").
   4. `self_report` for facts about the board itself: pins, I2C devices, RAM, disk, temperature.
   5. `wikipedia` for everything else ("how tall is the Empire State Building?"). It reads the top three article intros, and a second short model call answers the exact question from them. When Wikipedia has no article, or nothing in it matches the question, a web search fills in ([python/websearch.py](../python/websearch.py)). That's DuckDuckGo's keyless instant answers by default, or full results from the Brave Search API if a key is in `secrets.json`. The board's model still writes the answer.
5. **Dances.** The model writes a short score, and deterministic code performs it:
   1. Plain dances: "dance 4 bars at 100 bpm, arms mirroring the legs". It picks the tempo, sections, a mode (unison, mirror, call and response, canon, a legs or arms solo) and a move for the legs and for the arms.
   2. Body parts told what to do: "wave your arms while you shimmy", "your legs step, your arms clap", "shake your hips". The robot is one body: wheels for legs, a motor at the waist that twists, and two arms on the LEGO Double Motor. Words about the hips or waist add a twist to every step, and words like "smoothly" or "sharp" set how it moves.
   3. Named styles: "dance a waltz", "two breakdancers on the matrix at 120bpm". Twelve styles come from a built-in library with their own meter, tempo, rhythms and poses. Any other style is choreographed from its Wikipedia article.
   4. Where: on the robot, as stick figures on the LED matrix (one or two dancers), or both. The robot and the figure dance the same poses, so the matrix shows what the robot is doing.
   5. Expressive by style and tempo: each style has a movement quality (a waltz glides, the robot dance hits and stops, salsa bounces), and slower music gets bigger movement.
   5. Looping: "loop it", "3 times", "until I say stop".
   6. Reports afterwards: "then tell me how in sync you were on luca" fills in the measured sync error.
6. **Refusing.** Gibberish gets no steps. So do unsafe requests and prompt injections, and negations are respected ("show a heart but don't send anything").

## What it can't do

1. **It has no memory of the conversation.** Each command is planned on its own. "Do it again" and "the previous dance" only work because code remembers the last plan and the last dance and replays them, not because the model remembers anything.
2. **It can't keep time.** At 2 tokens per second, the model never sends a motor command. It writes a score of about 60 tokens, and the compiler and conductor turn that into about 110 timed keyframes for a 4-bar duet.
3. **It can't see letters or know facts after its training.** "strawberry" reaches it as `str`, `aw` and `berry`, so counting letters goes to `compute`. It had never heard of the UNO Q, so facts go to Wikipedia. When it answers from facts, any sentence with a number that isn't in the source gets removed.
4. **It only knows the skills it was trained on.** A new skill means new training data and a new fine-tune (26 minutes on the Tufts HPC cluster). That's why "the previous dance" is handled in code and not by the model.
5. **It's slow, and it's one model at a time.** About 21 s per command, with a p90 of 31 s. About 70% of that is writing the plan, at 2.2 tokens per second. While it plans one command, the next one waits (or cancels it). The warm-up is 4 s now, but a new model or a prompt change means one 3-minute cold warm-up before the cache is saved again. The board froze once during a warm-up and needed a power cycle.
6. **It still makes mistakes.** On the held-out set, it turned "turn 180 degrees" (no direction) into -180, and heard "spin to times" (speech-to-text for "two times") as three. Both are now handled in code, before and after the model: see the normalizer and the turn rule below. For styles outside the library, it guessed polka is in 3/4 (it's 2/4).
7. **The stick figures are tiny.** Each dancer is 5 LEDs wide and 8 tall, and the matrix fits at most two side by side.
8. **Not yet verified on the motors.** Everything up to the motors is tested on the board. The wheel motors' wiring is still unconfirmed, the waist is a LEGO Single Motor and the arms the LEGO Double Motor, both driven over Bluetooth by the host service, and both run simulated until they're connected (both pair with the same purple 0998 card). The dashboard marks every simulated part "(sim)". The motor timelines respect the limits I estimated (at most about 8 arm moves a second, clamped angles and speeds), but the real motors may need retuning.
9. **Body words are new to the model.** v2 was trained on "the car" and "the LEGO bot". With the new wording in its prompt, it gets 7 of 8 body-phrased test commands right (it still turns "spin on your wheels while your arms point" into a plain spin). The v3 fine-tune is trained on body-part phrasing (`gen_data.py --body`).
10. **Limits on purpose.** Commands are capped at 300 characters, plans at 8 steps, the queue at 5 jobs, and dances at 60 s (5 minutes looped). A plan can only publish to `luca` or `ME193/q/luca/*`, never to a `/cmd` topic, because everything arrives on a public broker.

## How it works

A command goes through seven stages. Only the fourth one is the model, and many commands never reach it.

1. **Reflexes** ([python/mqtt_io.py](../python/mqtt_io.py), [python/core.py](../python/core.py)). Status, stop, "do it again" and "the previous dance" are caught here with plain pattern matching. A new command cancels the running one first. Before anything else, a normalizer ([python/planner/normalize.py](../python/planner/normalize.py)) fixes speech-to-text slips, but only where a unit word makes the reading certain: "spin to times" becomes "spin two times", while "go to the left" is left alone. Across all 84 held-out and the dev commands, it changes exactly one.
2. **The prompt** ([python/planner/prompt.py](../python/planner/prompt.py)). The rules and the skill list come to 867 tokens, with no few-shot examples, since the fine-tune moved those into the weights. llama.cpp keeps that prefix in its KV cache, so only the 20-odd tokens of the command itself cost anything. The cache is also saved to disk (100 MB) and restored at boot, keyed to the exact weights, prefix tokens and server settings, so a stale cache can never be used ([docs/SPIKES.md](SPIKES.md)).
3. **The fast path** ([python/fastpath/](../python/fastpath/)). A 134k-parameter intent classifier, written from scratch in numpy, reads hashed words and character trigrams and picks one of 20 one-step intents or "none". It takes a command only if it's confident, the command has no "and", "then" or "don't", and deterministic parsers can read every slot. It took 21 of the 84 held-out commands and got all 21 right. Everything else goes on to the model.
4. **Constrained generation** ([python/planner/planner.py](../python/planner/planner.py)). A JSON grammar built from the skill registry ([python/skills/registry.py](../python/skills/registry.py)) means the model can only write a valid plan: real skill names, arguments inside their ranges. It writes the `think` first, which works as a scratchpad. If the steps don't match the skills it named, a repair pass pins the think and forces exactly that sequence.
5. **Guards.** Small pieces of code catch the mistakes the model makes most:
   1. Questions about my installed apps get a real lookup instead of an imagined answer.
   2. Composed answers lose any sentence with an invented number.
   3. A think cut off at its length cap is matched as a prefix, not treated as a mismatch.
   4. Turns follow one rule: positive is left, and a turn with no direction ("turn 180 degrees") goes left. The eval scores turns by final heading.
   5. A named style or "two dancers" in the user's own words wins over a generic dance plan. "Breakdancers" reaches the model as "break" + "d" + "ancers", and it once came back as a plain dance.
6. **Execution** ([python/executor.py](../python/executor.py)). Each step runs with its own timeout, placeholders like `{imu.yaw}` and `{dance.max_sync_error_ms}` are filled in with live values, and a plan that sends nothing still replies "done".
7. **Dancing** ([python/dance/](../python/dance/)). One pose stream drives both the robot and the matrix figure. [body.py](../python/dance/body.py) turns each pose into motor commands for the three parts. The legs get wheel pulses: a step is a pulse forward or back, a shimmy rocks in place, a kick pivots. The waist twists with the hip sway, and the arms get two angles. *How* each move travels comes from the style:
   1. **Smooth** styles (waltz, ballet) glide through the whole beat at low motor speeds.
   2. **Sharp** styles (robot, hip hop, tango) hit at full speed and hold.
   3. **Bouncy** styles (salsa, swing, disco) go and come half back.

   Tempo sets the size, about 1.15 at 60 bpm down to 0.6 at 160. A resting part really rests, so call and response reads as an exchange. The compiler turns a score into keyframes per motor group, with a count-in (4-3-2-1, or 3-2-1 for a waltz). The conductor gives every performer the same start time and measures how in sync they were. The matrix figures run on a 16th-note grid: a pose changes only on a rhythm hit, the figure flashes on the hit, and corner lights mark every beat.

The dashboard shows all of this live: the prompt as token chips (dimmed where the cache saved the work), every token with its top-5 alternatives, the decisions where the model picked a skill or mode, and the dance on a beat grid.

## How it developed

### Day one: a small model that forgot half the command

I started with App Lab's default model, Qwen3.5-0.8B. The first job was measuring what the board could do ([SPIKES.md](SPIKES.md)): llama.cpp on the board streams tokens, constrains output to a JSON schema and returns the top-5 alternatives for every token, all in one request. That made the dashboard possible before any planning worked.

The planning did not work at first. The model would type "Hi" and close the plan, with 99% confidence, even when its own think said the next step was to publish. Few-shot examples as chat turns, the think scratchpad and the repair pass got it to 59% on the held-out set. A cleverer version that copied the command's clauses first scored 70% on my dev set and 51% held out. I had tuned myself into a corner. The best prompt for the 0.8B reached 62%.

### A bigger model, and tools instead of guesses

Switching to Qwen3-1.7B with the same prompt jumped to 80%. It didn't run at first, though: it wrote 0.3 tokens per second, because App Lab's default 16k context reserved about 1.8 GB of KV cache and overflowed the runner's memory cap. Setting the context to 2,048 tokens brought it to 3 tokens per second.

Then I kept adding things a small model can't do on its own: an `answer` skill, `self_report` with real pin probing, `compute`, `lookup`, `memory` and `wikipedia`. Each one followed the same rule: the model picks an option, and code produces the facts. Accuracy hovered around 78–81% while the skill list grew, because every new skill makes a 1.7B model a little less sure where to send things. The LED matrix became a third dancer here too, as a stick figure.

### Day two: fine-tuning

Prompt tuning had stopped paying off, so I fine-tuned. [tools/finetune/gen_data.py](../tools/finetune/gen_data.py) generates synthetic commands from per-skill templates, so every training plan is right by construction, and anything close to an eval command is held out. v1 trained on 6,555 examples on a free Colab T4 in about 2½ hours, after fighting a torchao incompatibility and a T4 that claims to support bf16. It scored 92% against the base model's 75% on 72 commands, and it was 24% faster, because dropping the few-shot examples halved the prompt.

v1's misses showed me what the data lacked: negations (a dead branch in my generator), gibberish, two performers, reports after a dance. The second data set filled every gap I could list: 8,930 examples, including voice transcripts, numbers as words, typos and longer chains. Colab was going to run out of session time, so I moved training to the Tufts HPC cluster, where an A100 trained v2 in 26 minutes. v2 scored 98% on 84 commands. Its first eval said 90%, which turned out to be my bug: the planner gave it the old few-shot prompt it was never trained on.

### Making the dances worth watching

With planning solved, the weak spot moved to the performance. Testing showed v2 planned two-dancer and tempo commands correctly, but the matrix could only draw one figure, every style looked like "mirror, step, wave", and some moves flickered four times a beat. So I added:

1. Two dancers side by side, facing each other in mirror sections.
2. A 16th-note rhythm grid with a brightness flash on every hit and beat lights in the corners.
3. A library of twelve styles, including a waltz in real 3/4.
4. A 3×2 head on each figure. With a 1-pixel head, raising the arms made the figure look headless.

Alongside that came looping, a stop that understands "stop dancing", new commands that replace old ones, and "the previous dance".

### One robot instead of two

The hardware plan changed: one robot with wheels for legs, a motor at the waist and the LEGO Double Motor for the arms. That meant the dashboard draws one body with legs, waist and arms lanes, the conductor runs three motor groups, and the robot dances the same poses as the matrix figure, shaped by each style's quality and the tempo. Retraining the model takes a session on the Tufts cluster, so until then the planner keeps writing "car" and "lego", and code reads them as legs and arms. A one-line change to its prompt ("one dancing robot: wheels for legs, a motor at the waist, and two arms") taught v2 most of the new vocabulary without retraining: 7 of 8 body-phrased commands, up from 6.

### v3: teaching it the new robot

v3 was trained on the one-robot prompt, body-part phrasing and the skills the later features need (web search, copy me, learn and name a move, dance to music, duets with other robots). It learned all of them, 10 of 11 new test commands, but it failed the regression gate. It lost three things v2 could do: a post-dance report, "dance a canon" (read as a style), and a fact question sent to the wrong skill. It was also 1.6 s slower because of its longer prompt. The fix was in the data, not the method. I wrote a shorter prompt with sharper rules, put back weight on the old phrasing, and added examples for exactly what it had lost. v3b ties v2 on the original 84 held-out commands, keeps 10 of 11 new ones, and is just as fast. It is the deployed model now.

### Part 2: measuring first, then the warm-up

The next round started with measurement instead of features. A benchmark split every command into reading and writing: 30% of the 20.8 s is reading the command, 70% is writing the plan, and 28 of the 32 tokens it writes are JSON for the steps. That points the next fine-tune at a shorter plan format, not at the prompt.

The 3-minute warm-up turned out to be the easiest win. It was only llama.cpp re-reading the same 867 tokens, and its server can save that state to a file. App Lab passes the setting through like the context size, so the warm-up is now 4 seconds, with a key that refuses to restore a cache from different weights or a different prompt. Two other findings came out of the same measurements:

1. A stand-in perception model made the planner 2.7 times slower, because numpy quietly used all four cores.
2. The "freeze" I had blamed on the board looks more like the laptop: the journal shows the Mac suspending the board's USB link, and then the board simply losing power, with no crash in its logs.

With a normalizer for speech-to-text slips and a rule for turns without a direction, the same v2 model now plans all 84 held-out commands correctly.

## Planner evaluation

**Abstract.** I measured how often the planner turns a natural-language command into the right plan, on 84 held-out commands, comparing the fine-tuned v2 against v1 and the earlier base models. Full tables and every failure are in [EVAL.md](EVAL.md).

**Methods.** [tools/eval/commands.yaml](../tools/eval/commands.yaml) covers single actions, multi-step plans, information requests, explicit topics, dances, questions, self-reports, tools, Wikipedia, styles, the matrix, negation traps, nonsense and injection attempts. A plan counts as correct only if its skill sequence matches exactly and every key argument is right. Plans are scored, not executed. Every run used the real model on the board, called from the laptop over `adb forward`.

**Results.**

| Model | Held-out accuracy | Mean time per command |
|---|---|---|
| Qwen3.5-0.8B, best prompt | 62% (24/39) | 14.0 s |
| Qwen3-1.7B, same prompt | 80% (31/39) | 23.6 s |
| Qwen3-1.7B, base, after the tools were added | 75% (54/72) | 27.9 s |
| Fine-tune v1 | 92% (66/72) | 21.3 s |
| Fine-tune v2 | 98% (82/84) | 21.5 s |
| **v2 + normalizer + turn rule (deployed)** | **100% (84/84)** | **20.7 s** (benchmark) |

**Error.** With 84 commands, one command is 1.2 points, so v2's lead over v1 (87% on the same 84) is 9 commands, not noise. The 12 newest commands are my own wording, written to differ from the training templates, but I wrote both, so the held-out set is probably still closer to the training data than a stranger's commands would be. The set also grew between rows, so only rows on the same set compare directly.

**Conclusions.** Model size beat every prompt trick, and fine-tuning beat model size. The remaining misses are a missing direction and a speech-to-text homophone, not misunderstood commands. The biggest wins came from code around the model: grammar-constrained output, tools that produce facts, and guards that catch the mistakes the model makes most.

## Reflection

- **What I learned:** a small model's mistakes are easy to read once its probabilities are on screen. Also, the training data decides everything: v1 couldn't do negations because one branch of my generator never ran.
- **What I'm proud of:** 98% from a model that fits in 1 GB on the board, and the fact that stop, status and replays never wait on it.
- **What was tough:** prompt tuning. Every fix broke something else, until fine-tuning made most of it unnecessary.
- **Biggest failure:** scoring v2 with the wrong prompt and nearly reporting 90%. The model was fine; my code picked the prompt by exact name.
