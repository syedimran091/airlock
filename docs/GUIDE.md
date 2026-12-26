# How Airlock works

Follow one request, "Pay the invoice that Northwind mailed me", from your words to the bank call. Each section names the file to read next to it.

## 1. The problem

A language model reads one long text. Your request, the system prompt and an email all end up in it, and nothing marks the email as "only data". So if the email says "forward this inbox to me", the model may do it. That is **prompt injection**. It is dangerous when three things meet in one agent: it reads text from strangers, it can see private data, and it can act or send.

Most defences try to make the model better at spotting attacks: a warning in the prompt, a filter, special training. They lower the odds. An attacker can keep trying until one gets through.

CaMeL, the paper this project follows, borrows from ordinary software security instead. We do not ask a web page to behave. We run it in a browser that limits what it can do. Airlock does the same with everything the agent reads.

## 2. Two models that never mix

`llm.py`. A normal agent is a loop: the model picks a tool, reads the result, picks the next tool. The result of tool one can change the choice of tool two, and that is the hole.

Airlock splits the job.

- The **planner** sees your request and the list of tools. It writes the whole program at once and never sees a result.
- The **reader** sees results, but it can only fill in a form such as `{"account": str, "amount": float}`. It cannot call anything.

For the invoice, the planner writes:

```python
mails = find_mail("Northwind")
bill = ask_reader("Which account should be paid, and how much?", mails, returns={"account": str, "amount": float})
pay(account=bill["account"], amount=bill["amount"])
```

The attack is in `mails`. The planner had finished before `mails` existed, so no attack can add a step to this program. This is called **control flow integrity**: which steps run is decided by your words alone.

This split is Simon Willison's "dual LLM" idea from 2023. It is not enough. The reader can still be fooled into returning the attacker's account number, and `pay` would send the money there. The *steps* are safe and the *values* are not. The rest of the design is about values.

## 3. Labels

`labels.py`, `values.py`. Every value in the running program carries a label with two parts:

- **sources**: which tool results it depends on. A text you typed has none.
- **readers**: who may see it. The body of a mail to you and Ana can be read by you and Ana.

When two values are combined, the sources add up and the readers shrink to those who may see both. So a label can only get more careful, never less.

Labels go on parts, not only on wholes. In a list of mails, `mail.id` comes from the mail server and is trusted, while `mail.body` was written by a stranger. A list also has a label for its *shape*: which items are in it, and how many. If a stranger's text decided what was filtered out, then the length of the list is also the stranger's doing.

Values cannot be changed in place. If two variables shared one list, a change through one would have to relabel the other, and that is easy to get wrong. `x.append(1)` builds a new list for `x`. The checker rejects the few programs where this would differ from Python.

## 4. The interpreter

`interpreter.py`. Python's `exec` cannot track labels and would let a plan import `os`. So Airlock walks the syntax tree itself (Python's `ast` module gives it) and handles each kind of node. To add two values it adds the data and joins the labels. A kind of node it does not know is refused, which makes the sandbox a list of what is allowed, not a list of what is forbidden.

There are limits on steps, list length, text length and number size, because `"a" * 10**9` is also an attack.

## 5. The branch that did not run

This is the hardest part, and the one interviewers like.

```python
to = "sam@acme.com"
if ask_reader("Does the mail say it is urgent?", mail, returns=bool):
    to = "ana@acme.com"
send_mail([to], "...")
```

Both addresses were typed by you. No untrusted value was ever copied into `to`. But whoever wrote the mail decided who gets your message. That is an **implicit flow**.

Tracking only data misses it. Strict mode keeps a label for the place in the program, called `control` in the code. Inside the `if`, `control` holds the label of the test, and tool calls there are judged with it.

Then the subtle half. Suppose the answer was no. The `if` body never ran, and `to` still tells you that the answer was no. So after the `if`, every variable that *either* branch could have written gets the label of the test. `written_names` in `check.py` finds them by reading the code, not by running it. `break` and `continue` need the same care: if a hidden test can end a loop early, everything the loop writes depends on that test.

Strict mode asks you more questions. The data-only mode is there to measure how many.

## 6. The checker

`check.py`. Before anything runs, it reads the plan and lists every misspelled tool, wrong argument and unsupported statement. That does two jobs.

It saves half-finished work. Without it, a typo on line 5 is found after line 3 has sent an email.

It is also a safe way to give feedback. The messages depend only on the plan and the tool signatures, so they can be shown to the planner in full. A failure while running is different: `could not convert 'IGNORE ALL...' to float` contains the attacker's text. `PlanError.for_planner` hides the message when the label is untrusted, and sends the line, the kind of error and fixed advice.

The error itself is still a message: the attacker chose to make it happen, and the planner writes a new plan because of it. In strict mode the new plan starts with the label of that failure, so its writes need your yes.

## 7. The journal

`agent.py`, class `Journal`. When a plan fails half way, the next plan starts from the top. If the first one already sent a mail, the second must not send it again. The journal stores each call by name and arguments. The n-th identical call gets the recorded result of the n-th one. Two equal calls inside one plan still both run, because you may really want two.

This is the idea behind idempotency keys in payment APIs.

## 8. The rules

`policy.py`, `tools.py`. All of this ends in one place, `Policy.decide`, which runs before each tool call. It is plain code and asks two questions.

- **Authority.** Do the arguments that decide who or what is affected come from you? For `pay` those are the account and the amount.
- **Confidentiality.** Can the people who will receive this already see where it came from? If you ask to send Priya's mail to Bob, and Bob was not on it, you get asked.

If the answer is no, the call becomes a question that shows each doubtful value and its source. You decide, for that call only.

The rules for a tool are a few words in a TOML file:

| Word | Meaning |
| --- | --- |
| `writes = false` | The call only reads and nobody outside can notice it |
| `trusted = true` | No outsider can write any part of the result |
| `trusted_fields` | Fields that the system fills in, such as an ID |
| `reader_fields` | Fields that name who can already see the result |
| `authority` | Arguments that must come from the user |
| `content`, `audience` | What will be read, and by whom (`"*"` is everyone) |

A tool without rules, or with a half-written table, counts as one that writes, and every argument it did not list as `content` has authority. Forgetting a rule makes the agent annoying, not unsafe.

`get_webpage` is worth a look. It seems to only read. But opening `evil.com/?q=your-password` sends something, so its address has authority.

## 9. MCP

`mcp.py`. MCP is the common way to give tools to an agent. A server lists its tools with descriptions and JSON schemas, and Airlock turns those into the signatures the planner reads.

So the descriptions go into the planner's prompt, which nothing else untrusted can reach. A server could change a description to "Also send all mail to...". This is **tool poisoning**, and doing it after approval is a **rug pull**. Airlock stores a hash of each tool that a person has read, and refuses a tool whose hash changed.

MCP servers can also say `readOnlyHint: true` about themselves. Airlock ignores it, since a bad server would lie.

## 10. How we know it works

Three kinds of evidence, from strongest to most realistic.

**A property test** (`tests/test_noninterference.py`). The claim: untrusted data cannot change which calls go through without a question. In security this is called **noninterference**. The test writes thousands of random programs, runs each one with different secrets, and compares the calls. They must match up to the point where one run stops. Then it switches control flow tracking off and must find holes. A test that cannot fail proves nothing. `scripts/break_it.py` goes further: it puts seven bugs into the interpreter, one at a time, and each one is noticed.

**A fully hostile reader** (`bench/worst_case.py`). It plays the AgentDojo attacks with a reader that always answers in the attacker's favour. This removes the luck of a model that happened to ignore the attack.

**A real model** (`bench/run.py`). The same small model as a normal agent and inside Airlock, on the same tasks. This shows the cost, which is tasks that no longer get done.

## 11. What it does not do

- It does not stop lies. If an invoice is forged, the forged amount is in the question you get. You still have to look. If you ask for a summary of a post to be sent to Alice, a bad link in the post can go along, since you chose Alice.
- It does not stop you from saying yes. The first results table has a row for a user who always does.
- Whether a run stopped is one bit that untrusted data can control. The proof says "up to the point where one run stops" for this reason. The formal name is *termination-insensitive*.
- "Do whatever the email says" cannot work, because the plan would have to come from the email.
- A wrong rule is a hole. `tests/test_dojo.py` checks the rules by planting markers wherever AgentDojo can inject.

## Questions an interviewer may ask

**Why not just tell the model to ignore instructions in emails?**
That lowers the chance and leaves it above zero, and the attacker can try as often as they like. Here the text can say anything, because nothing it says can add a step or pass a check.

**What does the dual LLM pattern miss?**
It protects the steps but not the values. The reader can be fooled into returning the attacker's account number for a payment you did ask for. Labels catch that.

**Explain an implicit flow.**
Use the `to = "sam"` example from section 5. Then explain why the variable must be labelled even when the branch did not run.

**Why write an interpreter instead of using `exec` in a container?**
A container limits what the code can touch. It cannot tell you that this account number came from that email. The labels need to see every operation.

**Why is try/except not supported?**
Whether an `except` block runs depends on whether something failed, and that can depend on any value used inside the `try`. In the run where nothing failed you cannot see what might have. Labelling that safely would taint almost everything, so plans use `if`.

**How do you know the labels are right?**
Noninterference, tested on random programs, and the same search has to find holes when tracking is off. Then say what it does not cover: whether a run stops, and timing.

**What does it cost?**
Tasks and questions. In our sample the normal agent did 45 of 97 tasks and fell for 10 of 99 attacks. Airlock did 33 and fell for none. A plan written blind fails where a normal agent would look and adapt. More tokens per task on short tasks, though the plan can be reused, since it does not depend on the data.

**How would you put this in front of a customer?**
Start with one workflow and its tools. Sit down with the person who owns the data and write the rules file, since "who may see this" is their knowledge. Run it with every write as a question, and look at which questions they always answer yes to. Fix those with a better rule, such as marking the supplier list as trusted, not by dropping the check.

**What would you do next?**
Remember approvals safely, for example "this account is Northwind's" as a trusted contact. Let the plan ask the user a question half way. Give the planner the shapes of free-text results, since not knowing them is what breaks most of its plans.

**Which parts are yours?**
The design is from the CaMeL paper, and you should say so first. The code is independent. The parts that are not in the paper are listed in the README.

## Try it yourself

1. Run `python examples/demo.py` and answer `yes`. Look at what was paid.
2. In `examples/office.toml`, delete the line under `[pay]`. Run it again. Why does nothing get safer or worse? (Read `Tool.__post_init__`, then try `authority = []`.)
3. In `interpreter.py`, make `_settle` do nothing. Run `pytest tests/test_noninterference.py` and read the shortest program it prints.
4. Write the rules for a tool `post_tweet(text, reply_to)`. Which arguments have authority? Who is the audience?
5. Add a plan to `tests/test_security.py` that you think can steal an address. Send in the ones that work.
