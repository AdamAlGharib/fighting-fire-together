# Fighting Fire Together: Project Outcome Defense Script

Adam Al Gharib (101294544), Jacob McNeil (101291885), Vlad Jubea (101259927) · 6 December 2026

## Overview

**Length:** about 36 minutes in three parts of 11–12 minutes, including five short comedic beats. Hard cap: 38 minutes.
**Speakers:** Part 1 Jacob, Part 2 Vlad, Part 3 Adam.
**Conventions:** P1-0, P2-3 and so on number the slides within each part, starting from 0. *[Click N, …]* marks what each click reveals. *[SCREEN: …]* describes what is on screen. *[GAG …]* marks a comedic beat that is added in the edit.

---

## Part 1 (Jacob): The problem, the world we built, and why nothing worked at first (~11 min)

### P1-0: Opening hook [0:00–1:00]

*[SCREEN: title slide. The three boards play the opening episode on their own.]*

We're Jacob, Vlad, and Adam, and this is Fighting Fire Together.

What you see here is a visual representation of our wildfire environment. There are two scout drones that can see far, but can't fight fire, and three extinguishing drones that can put fire out, but they barely see past their own nose. Through multi-agent reinforcement learning, we have trained different models to make these different agents work together despite their different roles in order to stop our simulated forest fires.

By the end of this video you'll know about four lessons we learned, why the model in the centre performs the best, and why a feature we expected to matter most turned out not to.

### P1-1: Roadmap [~15 s]

*[SCREEN: Roadmap slide, no clicks.]*

We'll start with the inspiration and goals behind the project. Then we'll go through the training and environment adjustments it took to get our agents learning, along with the lessons we learned on the way. Finally, we'll look at the results and our attempt at learned communication.

### P1-2: Inspiration and goal [1:00–2:30]

*[Click 1, scout and extinguisher cards and the 17,000+ stat]*

Drones are already used in firefighting. As stated in our project proposal, they are a very important tool used by government organizations such as the U.S. Forest Service to help contain wildfires. The U.S. Forest Service flew over 17,000 drone flights in 2024, up from 734 in 2019. Drones are far cheaper than other heavy vehicles such as full helicopters and dousing tankers, they offer the ability to automate fire scouting and extinguishing, and most importantly, they're far safer for firefighters.

The different kinds of vehicles inspired our different kinds of agents. Helicopters, for example, are agile, able to reach remote areas, and are often used to scout for forest fires during times of heightened risk. In turn though, they cannot carry much water, so for big fire containment, giant dousing planes are used. These are far less agile and less often used, but they can carry a huge amount of water. Large airtankers such as the Boeing 737 FireLiner can hold 15,000 litres.

*[Click 2, our goals]*

We wanted an environment to reflect these facts. We built a team where different agents have different roles and have to work together. Our goals were to:

1. Get a team with two roles, scouts and extinguishers, to cooperate.
2. Compare cooperative multi-agent reinforcement learning, or MARL, algorithms against each other.
3. Study communication: how much it matters, and whether agents can learn their own.

### P1-3: Background: three algorithms in plain words [2:30–4:30]

*[SCREEN: one diagram per algorithm. Small citations in the corners, not read aloud.]*

We chose three different MARL algorithms to try and solve the problem. Each is trained in the environment, and all the agents develop an individual policy to tell them what to do. Note that since the scout and extinguisher agents have different actions, their policies will be completely different.

All three build on standard single-agent methods. PPO stands for Proximal Policy Optimization, a popular method that improves a policy in small, careful steps so one bad batch of experience can't wreck it. Agents start with untrained policies. During training, PPO uses the rewards to decide which action to use in what state, and creates probabilities for each action based on its historical benefit given the situation. Through clipping, it ensures that the changes to the probabilities are not drastic.

*[Click 1, IPPO]* IPPO, independent PPO: every agent learns as if it were alone. Each one has its own critic, which sees only what that agent sees. It's simple, but there is a credit-assignment problem: agents can't tell whether a reward came from their own action or a teammate's.

*[Click 2, MAPPO]* MAPPO, multi-agent PPO: the agents still act only on what they see, but during training the critic is allowed to look at the whole situation. This is called centralized training, decentralized execution. The critic has a bird's-eye view during training, but during execution, each agent operates under its own learned policy.

*[Click 3, QMIX]* QMIX works differently. There is no critic, no probabilities, and no clipping. Instead, each agent learns a value for every possible move in every state, and a mixer network combines those scores into a team score. When deciding what to do, it takes the action with the highest value. During training, each agent sometimes takes a random valid action to explore other possibilities. It's built so that each agent doing what is best for itself also does what is best for the team.

None of these was an obvious winner for our problem. The roles are different from each other, rewards are delayed (a scout's search pays off only many steps later, when an extinguisher puts the fire out), and the agents only see part of the map. So we built the environment and tested all three under identical conditions.

### P1-4: The environment [4:30–6:30]

*[Click 1, the environment frame]*

We built on the wildfire scenario of gym-multigrid, an open-source library of grid-world simulations, and added our roles and rules:

*[Click 2, legend and roles]*

- A 21 × 21 map. One round, from the first fire to the end, is called an episode, and lasts at most 150 steps, or moves. It ends sooner if the fire is completely extinguished before step 150.
- Two scouts see a 9 × 9 square around them. They can't fight fire; they report what they've seen.
- Three extinguishers see only a 5 × 5 square, move every other step, and put out fire in a 3 × 3 square.
- Three houses. Losing one is the worst outcome. They act as squares of particular importance.
- Fire spreads to neighbouring trees at random. One setting, the spread rate, controls how fast.

### P1-5: How we score a team

*[Click 1, main score]* The team shares one goal: put out every fire, quickly, and save the houses. We call an episode contained if every fire is out before time runs out. That's our main score.

*[Click 2, the two references]* We also built two baselines to compare the algorithms against:

- Random movement, as a floor. Any learned algorithm that can't beat random actions probably isn't working right.
- An oracle, a hand-written cheat that sees the whole map and sends each extinguisher to its nearest fire, as a ceiling. It's a strong guide to what's possible, though not a proof, because it doesn't plan as a team.

### P1-6: First failure: the random policy was winning [6:30–8:00]

*[Click 1, the reward chart]* After training our first IPPO and MAPPO models, both scored no better than moving at random on the task reward, and even slightly below it.

*[Click 2, 0%]* And they contained zero percent of fires. Something was definitely wrong.

### P1-7: Was our code broken?

*[Click 1, the oracle chart]* Our first thought was that we had implemented the algorithms incorrectly. We spent time checking them, but we couldn't find an issue. Then we checked with the oracle: at our original spread rate, even the oracle, which sees everything, contained 0% of three-fire episodes. Even a team that sees everything failed, so the fire was simply too fast.

*[Click 2, the curriculum]* Lesson one: before blaming the algorithm, check if the task can be solved. We slowed the fire to the fastest rate where the oracle could still fully contain it. We also added a training curriculum. During training, the agents first see one fire, then two, then three, then fires starting at random places, with the spread rate rising stage by stage. The gradual increase in difficulty lets agents learn basic skills without being heavily penalized, and then build more complex strategies on top of them.

### P1-8: Watching the agents taught us more than the numbers [8:00–10:30]

*[SCREEN: four cards in two clicks, then the reward-shaping strip.]*

Even with the environment fixed, the scores still told us the agents were failing. To see why, we first watched the environment run in a human-viewable mode, then built a GIF generator that records every episode. These are the visuals you see throughout this presentation. Now we could see the fire, the agents, what each one can see, and what the scouts report. The visual aid became our most useful debugging tool. Here's what it showed:

*[Click 1, memorized routes and walls]*

- **Later stages erased earlier ones.** After moving on to three fires in the curriculum, agents forgot how to handle the earlier stages. They were overfitting to new data far too easily. To fix this, 30% of the time the training curriculum now replays an earlier stage, so the policies stay general.
- **Memorized routes.** Every episode started from the same spawn tiles, and the fire started at the same tile every episode. Agents only learned one fixed walk to the fire's spawn point, not a reaction to a changing, unpredictable real-life fire. To fix this, we randomized start positions each episode so they would learn a generalizable firefighting strategy.

*[Click 2, pairs and later stages]*

- **Scouts travelling as a pair,** both looking at the same thing. This makes them cover less ground and is less efficient. To fix this, we shaped the scouts' reward to encourage them to be closer to unexplored ground. A scout that trails another now earns no reward.
- **Agents pushing into walls forever.** Scouts would move to walls and keep trying to move into them. Visually, it looked like they were stuck in the corner. At test time, each agent always picks its highest-scoring move, and once a scout was in a corner, that move kept pointing into the wall. This turned out to be part of a larger problem, which Vlad will come back to.

*[Click 3, reward shaping]* *[SCREEN: small citation: potential-based shaping (Ng et al., 1999)]*

Many of these fixes came from reward shaping: small extra rewards that point the agents in the right direction while the real goal is still far away. We used a kind that doesn't change what the best behaviour is (potential-based shaping). Initially, reward was calculated from the difference between healthy tiles and burning tiles. This presented a number of issues. First, agents were not penalized for fully burnt tiles at the end of the episode. Second, it did not reward agents for being proactive and hunting fires down. What we found was that extinguishers would stay in one location and repeatedly extinguish the same tiles. Part of that flawed behaviour was relating to reward. It offered the extinguisher agents the immediate reward of extinguishing, but it didn't properly encourage them to help with total fire containment by the end of the episode. To adjust, we used reward shaping to push the agents toward the behaviour we wanted. Now in addition to the shared task reward of the difference between healthy and burning tiles, there are also agent specific tasks that we rewarded them with depending on their role. Scouts received a reward for discovering and communicating previously undiscovered tiles and spotting fire. Extinguishers received rewards for getting known fires within their extinguishing reach.

No, the scouts searched and reported. With that being said, this did not solve the whole problem. Extinguishers still ignored messages from scouts. While the PPO algorithms saw marginal benefit, QMIX didn't see any improvement with reward shaping. There must exist other issues relating to the learning of the algorithms. From here, Vlad will explain some of our new discoveries and how we could get the models to learn more effectively.

---

## Part 2 (Vlad): Making them learn, and building a fair world (~12 min)

### P2-0: Part 2 intro [~15 s]

*[SCREEN: Part 2 intro slide, no clicks.]*

Thanks, Jacob. Our scouts were searching and reporting, but the extinguishers mostly ignored them. Here's why, and the four fixes that changed it.

### P2-1: The jitter mystery [0:00–2:30]

*[SCREEN: the slide opens on the big E2 clip. No click needed. Leave a 2-second pause after "again and again." for gag 5.]*

One of the first things we noticed was jittering, where extinguishers stepped back and forth between two tiles, again and again.

*[GAG 5, ~5 s: loop the jitter clip cut to a beat, like a dance, with captions of its thoughts: "Left? … No. Right? … No." Stop the music dead just before "The real cause was hiding in our training."]*

We tried giving the agents memory, so they'd remember where they were going. It didn't fix it. The real cause was hiding in our training, not in the agents.

*[Click 1, big clip fades away. Click 2 right after, the card with the small clip.]*

*[Click 3, the Before row]* Extinguishers move only every other step. But on the steps when they couldn't move, they still chose an action, and we trained on those choices as if they mattered. So half of every extinguisher's training data was noise: random choices that changed nothing, yet still got credit or blame.

*[Click 4, the Fix row]* The fix was an action mask, a list of moves each agent is allowed to make. It blocks moves into walls, which fixed Jacob's stuck scouts, and on steps where an extinguisher can't move, it allows only "stay". We call that second part the wait-step fix. Those steps then teach nothing, and the agent can even see which steps count.

### P2-2: The biggest single jump

*[Click 1, the chart]* This was the biggest single jump of the project. Containment went from 50 to 98, 22 to 100, 2 to 55, and 18 to 70% across the four stages. Most of that came from the action mask itself: on its own it already reached 88, 90, 52 and 72%.

*[Click 2, Lesson 2]* Lesson two: when agents behave strangely, check what you're training them on, not just what you're rewarding them for.

### P2-3: Getting extinguishers to act on reports [2:30–4:00]

*[Click 1, the sketch]* Two smaller changes made the extinguishers actually follow reports.

*[Click 2, scout sees / extinguisher hears]*

- Relative reports. Instead of "fire at grid square (12, 4)", an extinguisher receives "fire is 3 tiles right and 5 up from you". It no longer has to learn subtraction before it can act.
- And the reward now follows fires the team knows about, seen or reported, not every fire on the map.

With those changes, and longer training, 100k steps, extinguishers headed for reported fires, and MAPPO clearly beat random: about 50–60% of two-fire episodes contained, against 5% for random. This was still on our early, smaller map.

### P2-4: The meta-map [4:00–5:15]

*[Click 1, Step 1]* Three fires were still hard. A scout reported a fire only while it could see it. *[Click 2, Step 2 · before]* Once it moved on to search, the report disappeared.

*[Click 3, Step 2 · meta-map]* So we gave the team a shared memory, which we call the meta-map: every fire any agent has seen stays on it. Scouts report the remembered fire tiles nearest to them, so a fire stays reported after the scout has gone to search elsewhere.

### P2-5: The all-seeing coach [5:15–6:30]

*[Click 1, what the coach sees]* At the same time, we gave MAPPO's critic a global view: every agent's position, the houses, and how much is burning. This is the coach watching from above during training. The agents still act only on what they see.

*[Click 2, the 19% → 50% chart]* Together, containment of three fires went from 19 to 50%, better in every one of our five training runs and every scenario.

*[Click 3, the IPPO runs]* We also tested IPPO with the same memory reports. Without a coach that sees the whole picture, it was unstable: two runs learned well, two collapsed late in training, one never learned. \_ That was the first clear sign that centralized training matters here. But notice the footnote: old fire. Watching these runs is how we found our next problem.

### P2-6: The world was unfair, so we fixed the world [6:30–8:30]

Watching the video replays again, something looked wrong, and this time it was the fire, not the agents.

*[Click 1, the old-fire frame]* Here's the old fire, fifty steps into an episode: 115 tiles burning. It hardly ever burned out on its own.

*[Click 2, the calibrated-fire frame]* \_/ So we recalibrated the fire. We tried a grid of fire settings and ran random movement, the oracle and a trained team on each one. We kept the setting where the fire is a real threat but can still be beaten: random movement rarely contains it, while the oracle always does. This is that calibrated fire, from the same start with the same random moves: 14 tiles burning instead of 115.

*[Click 3, 100 → 20 and 3 → 15]* Two numbers made the difference. A burning tree used to burn for about 100 steps, two-thirds of an episode; now it burns for about 20. And the ground the extinguishers had just put out was safe for only 3 steps, so the fire re-ignited right behind them. \_ Our agents were bailing water out of a boat with a hole in it. Now it stays safe for 15 steps.

### P2-7: Hard, but fair [8:30–9:30]

*[Click 1, 7–43%, 100%, 3+ tiles]* Random movement now contains between 7 and 43% depending on the scenario, and the oracle 100%: hard, but fair.

We fixed one more unfairness. Houses were lost mostly when a fire started right next to one, which gave the team only about 20 steps to react. So houses are now placed at least three tiles from where fires start.

*[Click 2, the final environment]* That gives our final environment: realistic fire, rectangular houses with a safety gap, a 21 × 21 map, 2 scouts and 3 extinguishers.

### P2-8: The final recipe, and a third algorithm [9:30–11:00]

*[Click 1, the MAPPO chart]* We retrained everything on the final environment. On three fires:

- one-tile reports, where each scout reports only the one fire tile it sees right now: 41%;
- meta-map memory reports: 61%;
- memory reports plus the global critic: 91%.

On the fair fire, the coach is now the larger part of the gain. It also eased problems we had been patching separately: scouts idled and hugged walls far less, and extinguishers spread across fires instead of piling onto one.

*[Click 2, QMIX]* We also brought in QMIX as a third algorithm. Two changes made it competitive: keeping its memory of past experience across curriculum stages, and giving its agents recurrent networks, a short-term memory within an episode. That took it from 48 to 71%, the best setup without MAPPO's global critic, but still behind MAPPO with it. So with our hand-coded reports, the agent team works. But that raises a question.

### P2-9: The question [11:00–12:00]

*[Next slide: the Part 3 intro. No clicks.]*

So far the scouts' messages were hand-coded: we decided they report fire locations. Did we even need to tell them what to say?

Can a team invent its own language? If we give the scouts a handful of meaningless symbols and let them learn when to use each one, will the symbols come to mean "fire over here"? And will the extinguishers learn to listen?

Take a second and guess. Adam has the answer. :)

---

## Part 3 (Adam): Can they invent a language? Results and what we'd do next (~12 min)

### P3-1: Two kinds of message [0:00–1:00]

*[Click 1, the hand-coded card]* Thanks, Vlad. Here's what we actually gave them. In the hand-coded version, the scout sends up to three fire locations from the shared map, say "fire at twelve, four", and each extinguisher hears it relative to itself: "three right, five up from you". We decide what goes in that report.

*[Click 2, the radio buttons]* For learned communication, each scout gets sixteen symbols, numbered zero to fifteen. Think of sixteen buttons on a radio, with no translation: button 3 means exactly as much as button 8, until the team gives it a meaning.

### P3-2: One move, one button, every step [1:00–2:00]

*[Click 1, the example]* Here's a made-up example. A scout spots a fire near a house, moves east, and presses 3. On the next step, an extinguisher hears 3 and maybe heads for the house. If that kind of sequence keeps leading to fires being put out, training makes sending 3 more likely for the scout and heading for the house more likely for the extinguisher.

*[Click 2, both sides have to learn]* The catch is that both sides have to learn at once. If extinguishers ignore the symbols, the scout has no reason to use them consistently. If the scout sends symbols everywhere, the extinguishers have no reason to act on them. And the useful feedback may only come several steps later.

### P3-3: Nine setups, 45 runs [2:00–3:00]

*[Click 1, the 3 × 3 grid]* To test whether that happens, we ran our final experiment: nine setups, every combination of three algorithms (IPPO, MAPPO and QMIX) and three kinds of communication:

- no messages: each scout keeps what it saw to itself;
- hand-coded: scouts report remembered fire locations, our design;
- learned: each step, each scout picks one of 16 symbols with no built-in meaning, and the agents learn what to do with them.

*[Click 2, the numbers on the right]* Everything else is identical: same environment, same training length of 350,000 steps, same rewards. We trained each setup five times with different random seeds: different starting weights and different random episodes. That shows how much is skill and how much is luck. Then every model plays the same 100 fresh test episodes per scenario, none of which it trained on, including faster fires and fire layouts it never saw.

### P3-4: Share of test episodes contained [3:00–4:00]

*[Click 1, the table]* Here's three fires, our main scenario. Look at the hand-coded column: it brought IPPO from 18 to 53%, MAPPO from 57 to 91%, and QMIX from 62 to 83%.

*[Click 2, houses saved]* MAPPO also went from saving about 2.3 houses out of 3 to about 2.7.

Now the learned column: IPPO 19%, MAPPO 54%, and QMIX 70%, eight points above no messages. That looks promising, if you only look at those bars.

### P3-5: Learned symbols gave no reliable gain [4:00–5:00]

*[Click 1, the hand-coded rows]* To check whether any of these differences were real, we compared each training run with its matching no-message run, trained from the same seed. Each bar shows how many percentage points the messages added, and how sure we can be of it: the bar is the range we're 95% confident the true gain falls in.

Hand-coded reports helped every algorithm: plus 35 points for IPPO, plus 34 for MAPPO and plus 21 for QMIX. All three bars sit well clear of zero, so those gains are real.

*[Click 2, the learned rows]* Learned symbols are a different story: no change for IPPO, minus 3 for MAPPO, and plus 8 for QMIX. QMIX's 8 points looks like a gain, but every learned bar crosses zero, so none of them is more than what luck between training runs could explain.

So within our training budget, the learned channel gave no reliable improvement. The answer to our question is no: the team did not invent a useful language.

*[GAG 8, ~3 s: pause right after "no" for a game-show "wrong" buzzer and a big red X over the "Can a team invent its own language?" card. At 12:14, background with text, cross appears and disappears.]*

That leaves a question: did the scouts learn something the extinguishers ignored, or were the extinguishers listening to symbols that told them very little? We ran two tests to find out.

### P3-6: Symbols tracked the scout more than the fire [5:00–6:00]

*[Click 1, the map split into 16 regions]* First question: do the symbols say where the fire is? We split the map into sixteen regions and measured how much a symbol tells you about the region of the nearest fire, versus the scout's own region.

*[Click 2, the numbers]* The answer: 4–5% of the information about where the fire is, against 16–17% about where the scout is. The symbols mostly say "I'm over here", not "fire over there".

*[GAG 9, ~6 s: play a GIF from a learned-messages team with movie-style subtitles translating the scouts' symbols: "I'm here." "Still here." "Here again." Meanwhile the extinguishers wander. Freeze on the caption "Translation: nothing useful."]*

### P3-7: Reacting is not relying [6:00–7:00]

*[Click 1, the bars]* Second question: do the extinguishers listen? We swapped in the whole inbox from a different episode. With learned symbols, containment barely moved: 54% stayed 54%, and the random layout moved by one point. With hand-coded reports, the same swap dropped MAPPO from 91 to 67%, and from 89 to 63%.

*[Click 2, 30%]* Yet with learned symbols, about 30% of extinguisher moves changed. So they react to the symbols, but there's nothing useful in them to follow.

### P3-8: Could we make the channel more useful? [7:00–8:15]

*[Click 1, no messages and learned]* We tried giving the learned symbols more context to work with. As a reminder, with plain learned symbols MAPPO contained 54% of three-fire episodes, slightly below the 57% with no messages at all.

*[Click 2, the variants]* First, we let a scout's last symbol stay in the inbox until it sent a new one, and attached the position the scout sent it from. That reached 68%, a clear gain. To see where the gain came from, we took the position away and kept just the held symbol: it fell to 46%. With the position kept but only two symbols, one signal plus silence, it scored 62%, about the same as with sixteen. Letting symbols point within the scout's view gave 64%, no clear extra gain.

So the gain came mostly from the sender's position, which is information we supplied, not something the scouts learned. That's why our final learned design uses plain symbols: to keep the comparison honest. And for scale, hand-coded reports still reach 91%.

This matches known research. Teams can earn more reward without their messages meaning anything, which is why we measured what the messages carry instead of trusting the score. Methods that reward informative messages do exist, but they change the training rule itself, so all nine of our setups would have needed retraining.

### P3-9: Memory and a global critic [8:15–9:00]

*[Click 1, the three bars]* You saw these bars in Part 2: in our earlier study, current-view reports gave 41%, shared memory 61%, and adding the global critic 91%.

*[Click 2, final study and behaviour]* The final study, with fire-tile reports and the global critic, also reached 91%. And you can see why in how MAPPO's extinguishers behaved with hand-coded reports: they attended fires 47% of the time instead of 28%, and stepped back and forth on only 11% of moves instead of 30%. The report gives them a destination that stays put after the scout moves on.

### P3-10: Back to the opening clip [9:00–10:00]

*[Click 1, the three boards. They play and loop on their own.]* Remember the clip from the very start? Here it is again: the same three fires, spreading faster than anything our teams saw in three-fire training. Left to right, it's IPPO, MAPPO and QMIX, each the best of its five hand-coded training runs.

Watch the MAPPO team in the middle. Its extinguishers split up across the fires instead of piling onto one, and it puts out every fire well before time runs out, while the other two teams are still fighting.

*[Click 2, 91 → 65%]* But one replay is just an example. Across the full test on this faster fire, MAPPO's containment dropped from 91% at the trained speed to 65%. It still did best, but it's not unbeatable, and that's the honest picture of how well it handles a fire it never trained on.

### P3-11: Minutes per training run [10:00–10:30]

*[Click 1, MAPPO]* How expensive is each algorithm? Every run had the same amount of experience. On one CPU core, MAPPO took about 66 minutes, *[Click 2]* IPPO 72, *[Click 3]* and QMIX 89. So the best method was also the cheapest.

### P3-12: What we would test next [10:30–11:15]

*[Move this slide before the "Thanks for watching" slide in the deck.]*

*[Click 1, items 01 and 03]* If we kept going, we'd first reward scouts for sending information the extinguishers can actually use, and we'd vary house layouts and map sizes, to test situations the agents never trained on.

*[Click 2, items 02 and 04]* We'd keep both of our diagnostics, checking for fire information in the symbols and better containment when the right messages get through. And we'd add water refill, which brings a new decision: when to leave the fire and when to come back.

### P3-13: What we found, and thanks [11:15–12:00]

*[Click 1, 9 in 10 and 16 buttons]* To sum up: with shared fire reports and a global critic in training, MAPPO contained about nine in ten three-fire episodes. Giving scouts a radio with sixteen buttons was much harder: the extinguishers reacted to it, but never got a dependable way to find the fire.

*[Click 2, Thanks for watching]* Our code, results and every number in this video are in our repository. Thanks for watching.

*[Next slide: Sources, shown silently.]*

---

## References (Sources slide)

- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- de Witt, C. S., et al. (2020). Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge? arXiv:2011.09533.
- Yu, C., et al. (2022). The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games. NeurIPS Datasets and Benchmarks.
- Rashid, T., et al. (2018). QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning. ICML.
- Ng, A. Y., Harada, D., & Russell, S. (1999). Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping. ICML.
- Kottur, S., et al. (2017). Natural Language Does Not Emerge 'Naturally' in Multi-Agent Dialog. EMNLP.
- Lowe, R., et al. (2019). On the Pitfalls of Measuring Emergent Communication. AAMAS.
- Eccles, T., et al. (2019). Biases for Emergent Communication in Multi-agent Reinforcement Learning. NeurIPS.
- Tran Research Group. (2023). gym-multigrid [Software]. github.com/Tran-Research-Group/gym-multigrid
- Senkosky, E. (2025). How drones and AI are changing the way we fight wildfires. Grist.

---

## Production notes

- **Footage, all recorded** (each folder has a README or `index.md` on what every clip shows):
  - opening and P3-10 boards: `outputs/videos/side-by-side-hand/3@0.08/` (best hand-coded seed per algorithm: IPPO 8, MAPPO 11, QMIX 8);
  - gag 5 (jitter): `outputs/videos/presentation-clips/gag5-jitter_run3_steps26-48.gif`, MAPPO run 3 before the wait-step fix;
  - gag 8 (wrong buzzer): `gag8-wrong_card.gif`, the question card with the red X (add the buzzer in the edit);
  - gag 9 (subtitled symbols): `gag9-learned_mappo_3@0.06_episode20004_subtitled.gif`, MAPPO with learned symbols (seed 8), steps 41–67, where its scouts send symbols 2 and 14 on every step; `…_full.gif` has the whole episode without subtitles;
  - scouts stuck in a corner (P1-8, before the action mask): `gag2-wall_run1_2@0.05_seed10001.gif`;
  - old fire (P2-6): `outputs/archive/videos-200k-old-fire/`.
- **Figures:** 8 in `outputs/figures/communication/`; the labelled environment and a hand-coded vs learned episode in `outputs/figures/report/`.
- **Numbers:** round numbers on screen, exact ones in the notes for questions; every number here is in `docs/report_notes.md` or the result summaries.
- **Length:** if a part runs long, trim the P2-8 QMIX paragraph or the P3-11 cost slide first.
- **Gags:** caption every one, since many people watch muted, and never play one over a result. Use royalty-free sounds (record scratch, buzzer).
