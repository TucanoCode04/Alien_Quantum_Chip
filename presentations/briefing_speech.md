# Artifact X-5: the briefing speech

For `Artifact X-5 - challenge briefing.pptx`, Saturday morning before 12:00. About 12 minutes, then questions.
Davide (D) tells the chip and the scoring; Filippo (F) the platform, the logistics and the rules. Swap as you like.

**Never say which hidden laws there are**, not even as a joke or an example. In the Q&A: "that's what the data is
for".

---

## 1 · Title (D, 20 s)

"Good morning, and welcome to the QubiTO challenge. For the next 24 hours your team gets remote access to one very
strange quantum chip. Let me tell you where it came from."

## 2 · A chip nobody can explain (D, 45 s)

"A chip has been recovered. Origin: unknown. It behaves like a superconducting quantum processor: five qubits, driven
by microwave pulses. But it came with no datasheet and no wiring diagram, the labels on its qubits are scrambled, and
some of what it does matches no textbook.

It's the same chip for every team, and you operate it remotely, like a real lab: you send pulse sequences, it sends
back raw readout data. Your job: figure out how it works, then make it do what we ask."

## 3 · A challenge AI can't solve for you (D, 45 s)

"Why an alien chip? We've been on your side: we've competed in hackathons, and when a problem is pure software,
today's AI does most of the work.

So this is an experiment, not a coding exercise. The chip runs on physics we invented: no textbook and no AI has seen
it, and you can only learn it by experiment. And every experiment costs points.

AI is allowed, and you should use it: let it write your code. But which experiment is worth running, and what the data
means, is up to you."

## 4 · What you know, and what you don't (D, 45 s)

"Here's what you get. Five qubits, labelled 0 to 4, but the labels say nothing about where a qubit sits: the drawing
on the left is deliberately meaningless. Which qubits are connected is not published.

You get each qubit's frequency, only approximately. The CZ gate is accepted on any pair, whether or not it does
anything there: finding out is part of the game. Every shot starts with all qubits in zero."

## 5 · Four operations, then readout (D, 1 min)

"You control the chip with four operations. `set_flux` tunes a qubit's frequency. `pulse` is a Gaussian microwave
drive, with an amplitude, a frequency, a duration, a phase and DRAG. `cz` is the two-qubit gate, and `idle` lets
everything evolve.

One important thing: amplitudes are in hardware units, not angles. How much rotation one unit gives, qubit by qubit,
is yours to calibrate, like in a real lab.

An experiment is a list of operations, which qubits to read, and how many shots. And `quote` tells you its price for
free, before you run it."

## 6 · Raw IQ points, not bits (D, 40 s)

"You don't get bits. Every shot gives one point in the IQ plane for each qubit you measure: the raw signal of a real
readout. Telling zero from one is up to you: build your own classifier. And all the qubits you measure are read in the
same shot, so the correlations between them are in the data. The plot here is illustrative, not the chip's."

## 7 · Two tasks, 500 points (D, 45 s)

"What we ask: two states. A five-qubit GHZ state, worth 350 points, and a five-qubit W state, worth 150.

You submit only the operations. The server prepares the state on the true chip and computes the fidelity exactly, with
no shot noise. Any local phases are accepted: the frames are yours. Attempts are unlimited, each costs 5 units, and
your best one counts."

## 8 · Beat the textbook (D, 40 s)

"Your score on a task is F prime. Zero means you did no better than the obvious textbook circuit on this chip, or than
submitting nothing at all. One is a perfect state. What the textbook circuit reaches is secret, and you only see F
prime, with three decimals. So the textbook isn't enough: you have to understand this chip."

## 9 · Think before you probe (D, 50 s)

"Now the catch. Every charged query adds to your query cost Q, and Q shrinks your whole score: it's multiplied by one
over one plus Q over 600. Spend 600 units and your score is halved.

An experiment costs more with more shots, longer sequences and more qubits read. Calibration reports cost 3, task
attempts 5. Quotes, device info, the leaderboard and the discovery report are free. So price everything, and think
before you probe."

## 10 · Understanding pays at the end (D, 50 s)

"The leaderboard you'll watch all day shows the live score: task points times efficiency. But that's not the final
score. At the end we add the law bonus, from your discovery report: up to 175 points, and Q doesn't reduce it.

One hidden effect found and characterised is worth roughly 7 to 20 points. That's more than the few experiments it
takes to find it. So a high F prime is no reason to stop exploring. The bonus is revealed only at the end, and it can
change the ranking."

## 11 · Tell us what you found (D, 50 s)

"The report has three parts. Estimates: numbers with error bars, like each qubit's frequency, T1 and T2. Coupled
pairs: the pairs on which CZ entangles, and only those. And effects: what no textbook predicts, with the qubits, your
model, its parameters and the experiments that show it.

Right claims earn, wrong claims cost: don't claim what your data doesn't support. Honest error bars win. Textbook facts
earn nothing. The report is free and only the latest one counts, so send one early and update it."

## 12 · Your first experiment in 10 minutes (F, 1 min 30 s)

"Now the practical part. The server is the address on the slide. Download the client, one Python file that only needs
NumPy, and the handout, which has everything we're saying now and more. On Windows PowerShell, write curl.exe instead
of curl. The server's home page also has buttons for both, and it's the live leaderboard.

Each team gets its API key from us in person, right after this. Put the URL and the key in environment variables, so
the key never ends up in a notebook you share: export in a terminal, or `os.environ` in a notebook.
Then: `dev.info()` to see the chip, `dev.quote()` for free, `dev.run()` to spend. The example notebook runs a full
first experiment.

Questions and problems during the night: our Discord, the link at the bottom."

## 13 · Rules of the lab (F, 50 s)

"The rules. AI tools of any kind are allowed. One API key per team: don't share keys, data or findings with other
teams. Every query is logged with your team. Use only the documented API: attacking or overloading the server means
disqualification. And the chip is a black box: we don't answer questions about its physics."

## 14 · 24 hours on the chip (F, 40 s)

"The chip opens today at 12:00 and closes tomorrow at 12:00. Before 12:00 you can already download everything, set up
your code and get quotes: nothing is charged until the chip opens. After 12:00 tomorrow, the last discovery report you
sent counts. Presentations are Sunday from 12 to 14, and the law bonus is revealed with the final ranking."

## 15 · The chip is waiting (D, 15 s, then Q&A)

"That's it. The chip is waiting for your first pulse. Questions about the rules and the platform are welcome; questions
about the physics, ask the chip."

---

## Likely questions

- **Can we use AI?** Yes, any.
- **Is there a simulator we can run offline?** No: the server is the only source.
- **Is the chip the same for everyone?** Yes, one chip for all teams.
- **Does CZ work on every pair?** It's accepted on every pair; what it does there is for you to find out.
- **Can we lose points?** Q lowers your live score; a wrong claim in the report costs; nothing else.
- **What if the server doesn't answer?** Try again after 2 minutes, then Discord.
- **Anything about the hidden laws:** "That's what the data is for."
