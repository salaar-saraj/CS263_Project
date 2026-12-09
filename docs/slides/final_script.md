# Video script

## 1. When to Compile: Cost-Aware JIT Decisions for Python Graph Kernels

Hi, I'm Salaar Saraj, and my project is called When to Compile. Compiled code runs faster, but compiling takes time, and a program doesn't know in advance how long it will keep running. So when is it worth stopping to compile? I built a runtime that answers this while the program runs.

## 2. Compiling pays off only if you run long enough

Python can run a graph operation in two ways. NumPy has no setup, but each call is slower. Numba is a just-in-time compiler. It takes about 0.13 seconds to compile once, and then each call is much faster.
These charts show the total time for adding up each node's neighbors. On the small graph, compiling pays off after about 3,300 calls. On the large graph it takes only 36. Across all the graphs I measured, this ranged from one call to 70,000 calls. So no single number is right, and the program doesn't know how many calls are coming.

## 3. The classic answer, and why it was not enough

The classic answer comes from a problem called ski rental. If you don't know how many days you'll ski, you rent until you've spent as much as buying would cost, and then you buy. Here, NumPy is renting and compiling is buying.
This is where my project was at the in-class presentation, and it worked. Always compiling was over 8,000 times slower in the worst case, which is a tiny program. Compiling after 100 calls was up to 46 times slower. The rule stayed under two.
But that result is expected, because the theory promises about two. And it needs the compile time and both speeds measured in advance. The feedback I got was to go further: what if those costs are unknown, or change while the program runs? That is what the rest of this talk is about.

## 4. What this project adds

Here are my four main contributions.
First, a runtime that needs no calibration. It learns the costs while running, and its decision rule doesn't need to know how fast the compiled code will be, which you can't measure before compiling.
Second, it can change its mind. If compiling turns out to be a mistake, it goes back to NumPy. In one test that took the worst case from 7.4 down to 1.8.
Third, it can decide for several kernels together, because I found that they share compile work.
And fourth, I showed that compiling Numba in a background thread works, even though Python normally runs one thread at a time. The longest freeze dropped from 130 milliseconds to between 10 and 38.

## 5. How our runtime decides

The runtime works in three steps.
Step one: run NumPy and add up the time spent. Step two: when the total NumPy time reaches the compile cost, compile. At the start the compile cost is only a guess, 0.15 seconds. After the first compile, it uses what it saw.
The classic rule counts the time you lost compared with Numba, so it needs Numba's speed. Mine counts total NumPy time, so it doesn't, and with an exact compile cost it still stays within about two times the best choice.
Step three: keep checking. Once in a while it times the other option, and switches if that one is faster.
Collecting this information isn't free, so I measured it: at most 0.65 microseconds per call. Measuring everything in advance took 5.7 seconds.

## 6. Implementation: one wrapper, two versions

Here is how it is built. A kernel is one small computation, like a neighbor sum. You give the runtime two versions of it, NumPy and Numba, and a function that says how big the input is. You get back one function, and you call it like normal.
Inside, each call goes through three parts. The timer measures calls, and for very short calls it only samples some of them, so timing stays cheap. The decision part compares the time spent with the compile cost. And the speed table remembers how fast each version is for each input size, because the best choice can change with the size.
To test it fairly, every run starts in a fresh Python process, so Numba always starts uncompiled. The main results in this talk come from over 3,000 of these runs, and the code has 85 automated tests.

## 7. Watch it run: 1,000 neural network layers

Let's watch it run. This is a replay of real measured runs, slowed down three times. The program computes a graph neural network layer 1,000 times. Each layer has two kernels: a custom message along every edge, and a matrix multiplication.
Watch our runtime at the top. It starts slowly, because it is on NumPy. Then it pauses to compile, and then it speeds past everything except the green bar. The green bar is the best I could do by hand, and it was told the right answer in advance.
Our runtime finishes in 0.78 seconds. Always using Numba takes 1.12, the 100-call rule takes 1.48, and NumPy is still going. It ends at 4.4 seconds. So ours is more than five times faster than NumPy here, without any setup.

## 8. Why it wins: it compiles only the part that benefits

This shows why. It is the same program, shorter, with the total time as it runs. At first our runtime, in black, follows NumPy exactly. Around layer 36 it has spent enough, so it compiles. That is the jump. After that the line is nearly flat.
Now look at the labels in the corner. The edge messages switched to Numba. The matrix multiplication stayed on NumPy, because NumPy already calls a fast library for that. Nobody told the runtime this. In every run where it compiled, it picked only the messages.
Over the 12 combinations of graph size and length that I tested, our worst case was 1.6 times the best fixed choice. The 100-call rule reached 2.9, always NumPy 8.8, and always Numba 71. It isn't always the fastest, but it is never far off.

## 9. It works when costs are unknown or changing

Next, harder situations, which is what the feedback asked for. Shorter bars are better, and this is a log scale. Gray is the 100-call rule, orange is the version that measured everything in advance, and blue is our runtime, which starts with only a guess.
With the same input repeated, the 100-call rule was up to 200 times slower than the best choice, and ours stayed at 1.7. When the input changes during the run, ours is 1.8. When other programs use the CPU, everything gets harder. Ours reached 2.8, but measuring in advance reached 4.8, because those measurements are now out of date.
This is the finding I didn't expect. Learning while running did as well as, or better than, measuring first, in the worst case of every group.

## 10. New idea: let kernels split the cost of compiling

This is the most technical part. Real programs have several kernels, and I found that they share compile work. The first compile pays for about 110 milliseconds of setup that the others then reuse.
So deciding for one kernel at a time waits too long. It is like friends renting a cabin. Alone, it is too expensive for each of them. Together, it is worth it.
In the animation, all five kernels spend the same time on NumPy. On the left, each one waits until it can pay the full price alone, about 200 milliseconds. On the right they pool their time. Together they reach the shared price when each has spent only 81 milliseconds, so they compile much earlier.
Finding the best group is a known graph problem, called maximum-weight closure. The costs I measured form a tree, so one quick pass solves it.

## 11. Deciding together lowers the worst case

On the left, compiling seven kernels separately would take about 1.3 seconds. Together, in one program, it takes about half a second.
On the right is the worst case over two programs and six lengths. Deciding alone gives 1.93. If each kernel knows about the shared cost but still decides alone, it is 1.80. Deciding together gives 1.55.
I also worked out a guarantee. If the costs are exact, and ignoring timing overhead, deciding together stays within two times the best fixed choice for any number of kernels. Deciding alone has no such limit, and it can get worse as you add kernels.
It isn't always better. At 1,000 rounds it compiled too early, and deciding alone was faster. It also needs the compile costs measured in advance, unlike the main runtime.

## 12. Finding: compile only where no library exists

Another finding is about when compiling is worth it at all. For a plain sum of neighbors, on the left, the SciPy library takes 0.8 milliseconds and Numba takes 0.9. SciPy has nothing to compile, so compiling never pays off there.
On the right is a custom calculation with no library version. There, Numba is about two and a half times faster than NumPy, and in other settings I measured up to 23 times.
So check for a library first, and compile the custom parts.

## 13. What we expected, and what is new

I want to separate what the theory predicts from what I only learned by measuring.
On the left is what I expected. Large graphs break even sooner, the worst case stays near two, and a fixed rule fails on some inputs. These confirm the rule.
On the right is what I didn't expect. Learning while running matched or beat measuring in advance. Kernels share most of their compile cost, which led to the joint policy. Compiling in a background thread works in Python, because Numba releases Python's lock for most of the compile. A busy CPU slows compiling by three and a half times, but the neighbor sum by only about two, so the break-even point moves. And when every call uses a different graph, you have to count savings across all the graphs. Counting per graph was up to four times slower.

## 14. How this builds on earlier JIT research

This builds on earlier research. The Jalapeño Java virtual machine compares estimated cost and benefit before it recompiles a method. Hong analyzed this kind of decision like ski rental, with known costs. Tian and others showed that the best optimization depends on the input. Kulkarni showed that compiling more aggressively helps when there are spare cores.
What is different here is the setting. The time of one graph call changes by orders of magnitude with the input, so counting calls says little. The costs start unknown, the runtime can go back, and kernels that share compile work can decide together.

## 15. Where it falls short

There are limits. On million-node graphs, one slow NumPy call can cost more than compiling, so the worst case was five to seven times the best choice. I have since written a fix that avoids one of those calls, but I haven't measured it yet.
On a busy CPU the worst case was 2.8. The first decision also depends on the starting guess, and a guess ten times too low gave a worst case of 13. The compile cost is the one thing you can't see until you pay it.
And everything ran on one laptop, with one thread and generated graphs. Real graphs and other machines would be the next step.

## 16. Programs can learn when to compile

To sum up. A fixed rule for when to compile fails somewhere, because break-even ranged from one call to 70,000. My runtime learns what it needs while the program runs. On graphs up to 100,000 nodes, without other programs loading the CPU, it stayed within 1.8 times the best fixed choice in my tests. It compiles only the parts that benefit, it can undo a mistake, and when kernels share compile work, they can decide together.
The main lesson for me is that the formula is the easy part. The hard part is the costs: learning them cheaply, noticing when they change, and sharing them. Thank you.
