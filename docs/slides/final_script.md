# Video script

## 1. When should a program stop and compile?

Hi, I'm Salaar. My project is about a simple question: when is it worth stopping a program to compile part of it? Compiled code runs faster, but compiling takes time, and you don't know in advance how long the program will keep running. I built a runtime that makes this decision while the program runs, for graph computations in Python.

## 2. Compiling is a bet on how long the program will run

Here are the two options. NumPy starts right away. Numba is a just-in-time compiler: the first call takes about 130 milliseconds to compile, and after that each call is five to ten times faster on these graphs.
The task here is adding up each node's neighbors. On the small graph, on the left, you need about 3,300 calls before compiling pays off. On the large graph, on the right, only about 36. So no single number of calls is right for every graph. That is why a rule like "compile after 100 calls" fails.

## 3. The starting point: rent until you have paid the price

The starting point is a classic problem called ski rental. If you don't know how many days you'll ski, rent until you've spent as much as buying would cost, and then buy. You never pay more than about twice the best possible choice.
Here, NumPy is renting and compiling is buying. The break-even point is the compile time divided by the time Numba saves on each call.
I expected this to work. It explains why large graphs break even sooner, why a fixed counter fails, and why the worst case is near two times. Those are the expected benefits.
But there is a catch. This formula needs the compile time and both speeds in advance, and a real program doesn't know them.

## 4. Our runtime learns the costs while the program runs

So I built a runtime that needs no measurements in advance. It works in three steps.
First, it starts with NumPy and adds up the time spent. Second, when that total reaches the compile cost, it compiles. It starts with a guess of 0.15 seconds, and after it has compiled something, it uses the time it actually saw. The useful trick is that this rule doesn't need to know how fast Numba will be, which you can't measure before compiling.
Third, it keeps checking. It tries the other option once in a while, with a target of spending at most 2 percent of the time on that. If NumPy turns out to be faster, it goes back.
Collecting this information has a cost too, so I measured it. It is under one microsecond per call, and very short calls are only timed occasionally. Measuring everything in advance took 5.7 seconds.

## 5. It compiles only the part that benefits

Here is the runtime on a realistic example: one layer of a graph neural network, computed 300 times. Each layer has two parts. One is a custom message along every edge, where Numba is much faster. The other is a matrix multiplication, where NumPy is faster because it calls an optimized library.
Follow the black line. It starts on top of NumPy. Around layer 37 it has paid enough, so it compiles, and that is the jump. After that it is almost flat.
It compiled only the message part and left the matrix part on NumPy. Nobody told it to do that. It finishes in 0.48 seconds, against 1.30 for NumPy and 0.86 for the 100-call counter. Always using Numba is close, at 0.52.
The green line is faster, but it was told the right answer in advance. Across all 12 settings I tried, our worst case was 1.6 times the best fixed choice. For the counter it was 2.9, and for always compiling it was 71.

## 6. It holds up when costs are unknown or changing

I then tested harder situations. The bars show the worst case compared with the best fixed choice, so shorter is better. This is a log scale.
Gray is the 100-call counter. Orange is the version that measured everything in advance. Blue is our runtime, which starts with only a guess.
When the same input repeats, the counter can be 200 times slower than the best choice, and ours stays at 1.7. When the input changes during the run, ours is 1.8. Going back to NumPy matters here: without it, the same test was 7.4 times slower.
The hardest case is when other programs are using the CPU. Ours rises to 2.8, but measuring in advance is worse, at 4.8, because those measurements are now out of date.
The surprise is that learning while running did as well as, or better than, measuring first in the worst case.

## 7. Shared compile work calls for a joint decision

This is the most technical part of the project. A kernel is one small computation, like a neighbor sum. Real programs have several, and I found that they share compile work. The first compile pays about 110 milliseconds of setup that the others reuse. Compiling seven kernels separately would take about 1.3 seconds. Together in one program, it takes about half a second.
So deciding one kernel at a time can be wrong. Each one may look not worth compiling alone, while the group is worth it. It is like friends splitting the cost of a cabin.
Our joint policy looks for a group whose total NumPy time covers the group's shared cost. In general this is a known graph problem called maximum-weight closure, which can be solved with a minimum cut. The costs I measured form a tree, so one quick pass is enough.
It lowered the worst case from 1.9 to about 1.5. It isn't always better. In medium-length runs it sometimes compiled too early, and deciding alone was better there.

## 8. What we expected, and what surprised us

I want to separate what the theory predicts from what I only learned by measuring.
On the left is what I expected. Large graphs break even sooner. The worst case stays near two times. A fixed counter fails on some inputs. These results confirm the rule, but they aren't surprising.
On the right is what I didn't expect. First, for a plain neighbor sum, the SciPy library is already as fast as Numba, so compiling isn't worth it. Compiling helps when no library version exists. Second, Python normally lets only one thread run at a time, so I thought compiling in the background wouldn't work. It does, and it cut the longest pause from about 130 milliseconds to between 10 and 38. Third, a busy CPU slows compiling more than it slows the neighbor sum, so the break-even point moves. And fourth, compile costs are shared, which led to the joint policy.

## 9. How this connects to earlier JIT research

This builds on earlier work. The Jalapeño Java virtual machine compares the expected cost and benefit before it recompiles a method. Hong, in 2006, analyzed this kind of decision as an online problem like ski rental, but assumed the costs are known. Tian and others showed that the input matters when optimizing programs. Kulkarni showed that compiling more aggressively helps when there are spare cores.
My setting differs in a few ways. The time of one call changes by orders of magnitude with the graph, so counting calls says little. The costs are learned while running. The runtime can go back when compiling was a mistake. And kernels share compile costs, so they can decide together.

## 10. Where it falls short

There are limits. On graphs with a million nodes, a single slow NumPy call can cost more than compiling, so our runtime was five to seven times slower than the best choice in the worst cases. I have since changed the runtime to avoid one of those slow calls, but I haven't measured the effect yet.
On a busy CPU the worst case was 2.8, because the compile time changes and you can't see it before compiling. A very bad starting guess also hurts. If the guess is ten times too low, the worst case is about 13.
In very short programs the overhead shows up, although it is only about two milliseconds. And everything ran on one laptop, with one thread and generated graphs.

## 11. Let the program decide when to compile

To sum up. When to compile depends on the graph, the computation and the machine, so a fixed rule fails somewhere. A runtime can learn what it needs while the program runs, with very little overhead, and on graphs up to 100,000 nodes on an otherwise idle machine it stayed within 1.8 times the best fixed choice in our tests. And when computations share compile work, deciding together lowers the worst case.
The main lesson for me is that the hard part isn't the break-even formula. It is knowing the costs, and the compile cost is the one you can't see until you pay it. Thank you.
