# Nepali AI Blind Human Evaluation — Judge's Guide

Thank you for helping evaluate AI-generated Nepali responses! Your judgment as a fluent native Nepali speaker is the **gold standard** of this research study. Automated scores cannot reliably tell whether a Nepali sentence sounds natural, loses meaning, or gets confused between similar words — **only native human readers can.**

---

## 1. Why Are We Doing This?

Small open-source AI models often struggle with Nepali. Researchers debate two main ways to adapt AI models for Nepali:
1. Keep Nepali in **native Devanagari script** (improving how the model reads/processes Devanagari), or
2. Convert Nepali into **Romanized Nepali** (Latin letters, like how people text on WhatsApp/Facebook).

In this study, we tested multiple adaptation approaches across the **exact same 40 Nepali reading-comprehension questions**. Your job is to **blindly judge the quality of each AI response** without knowing which model or method generated it.

Once enough judges finish:
- We combine everyone's ratings across all 40 passages to see which approach actually produces the most **natural** and **accurate** Nepali to real human readers.
- Because the app automatically assigns overlapping **Anchor Passages** across judges first, we also measure **inter-annotator agreement (ordinal Krippendorff's α)** — no matter how many volunteers participate or how many passages each person completes!

---

## 2. How the Website & Smart Queue Work

- **Blind Setup:** Every response has an anonymous ID (like `EVAL_0200`). Model names and training methods are completely hidden, and the 18 responses inside each passage are freshly shuffled for each judge.
- **Why Devanagari on the Left, Mixed Scripts on the Right?**
  - The **left side** always shows the **Passage (`अनुच्छेद`), Question (`प्रश्न`), and Gold Reference Answer (`सन्दर्भ उत्तर`) in Devanagari** so you can read comfortably once per passage without eye strain.
  - The **right side** shows **18 blind AI responses** for that passage one by one — some in **Devanagari** and some in **Romanized Nepali**.
- **Flexible "Any-N" Passage Queue (No Fixed Packs!):**
  - You do **NOT** need to pick a pack (`A1–A4`) or commit to 300+ cards up front!
  - Every passage takes about **3–4 minutes** (`18` short responses covering all tested models fairly).
  - You can complete **just 1 passage**, or keep clicking **"Evaluate Another Passage →"** for 3, 5, 10, or more passages — the smart queue automatically picks the passage that helps the study most without ever duplicating or overwriting another judge's ratings.
  - **Personal Resume Code (`NAME-XXXX`):** When you enter your name, you get a short Resume Code (e.g., `PRIYA-4K8M`). Every click saves automatically to the database, and you can paste your code on any phone or laptop to pick up right where you left off.

---

## 3. Step-by-Step: How to Judge

1. **Open the evaluation link**, type your **Name**, and click **Start My First Passage (~3 min) →** *(or click **I have a Resume Code** if resuming on another device)*.
2. **Set your reading comfort** (top right):
   - Click `☾` for **Night Reading Mode** (low-glare dark theme) and `A−` / `A+` to adjust Nepali text size.
3. **Read the left pane once:** Read the **Question**, **Gold Reference**, and **Passage**. *(Once you know the passage, click `Collapse` to keep the screen even cleaner.)*
4. **Rate each of the 18 Blind AI Replies on the right:**
   - **Step 1:** Click **Fluency (1–5)** — how natural & readable is the Nepali?
   - **Step 2:** Click **Factual Accuracy (`Wrong / Partially Right / Correct`)** — score factual accuracy independently, even if the reply starts looping later!
   - **Step 3 (Optional):** If something is noticeably broken (a loop, wrong fact, homograph mix-up, wrong script, etc.), click **`+ Flag an issue or add a note (optional)`** and pick the tag(s) that apply.
   - **Step 4:** Click **Next →** *(or turn on **`Auto-next`** at the bottom-left so picking both scores advances automatically whenever the issue drawer is closed)*.
5. **Take the built-in micro-break:** After all 18 replies for a passage are rated, a **Passage Complete** screen appears with your **Resume Code**. Click **Evaluate Another Passage (~3 min) →** to continue, or **I'm Done for Now** to stop cleanly.
6. **Optional personal backup:** Your ratings are already saved live in the database; you can also click `Menu ▾ → Export my ratings` anytime for a JSON or CSV copy.

*(Optional desktop keyboard shortcuts: `1`–`5` for Fluency, `Q` / `W` / `E` for Wrong / Partial / Correct, `T` to toggle issue tags, `Enter` or `→` for Next, `←` for Back, `?` for Guide.)*

---

## 4. Exact Scoring Rubric (Read Carefully!)

### Scale 1: Fluency & Naturalness (`1` to `5`)
*Question: "How grammatical, clear, and natural is this Nepali — within whatever script it is written in?"*

| Score | Label | What It Looks Like | Devanagari Example | Romanized Example |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Broken** | Unreadable gibberish, empty response, or stuck in an endless repetition loop. | `अोकर्डियोनज, अोकर्डियोनज, अोकर्डियोनज...` | `tapainko anuchchhedanako lagi, tapainko anuchchhedanako lagi...` |
| **2** | **Poor** | Barely understandable; heavily broken grammar, mangled words, or cuts off incoherently. | `राष्ट्रपति पद ले सिफारिस को लागि भएर...` | `yo kura garna sakdaina bhanera kura bhayo ra...` (garbled) |
| **3** | **Okay** | Meaning is understandable, but phrasing feels stiff/robotic, has noticeable spelling/grammar slips, or ends abruptly. | `अकोर्डियन बजाउनको लागि बल दिनुहुँदैन। बल दिनुहुँदैन भने बेलोज...` | `yasale tapainko hat shanta chha bhani su nishchit garchha.` |
| **4** | **Good** | Natural, grammatical, clear Nepali with at most minor awkwardness or tiny spelling quirks. | `अकोर्डियनमा अतिरिक्त आवाज प्राप्त गर्न बेलोजको प्रयोग गरिन्छ।` | `piyanoma jasto thulo awajko lagi kunji dherai thichnu pardaina.` |
| **5** | **Native** | Reads effortlessly and cleanly, just like a fluent native Nepali speaker wrote it. | `पियानोमा जस्तो कुञ्जीलाई जोरले थिच्नु पर्दैन; थप आवाजका लागि बेलोजमा दबाब दिनुपर्छ।` | `piano ma jasto kunji dherai thichnu pardaina, thap awaj ko lagi bellows ma dabab dinuparchha.` |

> **Golden Fairness Rule for Romanized Nepali:**
> Do **NOT** lower a score just because a response is written in Romanized Nepali or uses normal everyday Nepali texting spellings (like `xa`, `chha`, `tapai`, `pani`, `huncha`). Rate it **4 or 5** if a native Nepali reader finds it clear and natural! Lower the score **only** if grammar breaks, words are garbled, or spelling causes real confusion.

---

### Scale 2: Answer Correctness (`0`, `1`, `2`)
*Question: "Does this response accurately answer the question based on the passage?"*

| Score | Button | Rule |
| :---: | :--- | :--- |
| **0** | **Wrong / Off-topic** | Contradicts the passage, invents false facts, answers a different question, is empty, or only repeats the question back without answering. |
| **1** | **Partially Right** | Contains the right idea or quotes a relevant part of the passage, **but** is incomplete, vague, cuts off mid-answer, or mixes correct info with wrong/irrelevant text. |
| **2** | **Correct** | Clearly and accurately answers the question consistent with the passage and gold reference — **even if phrased in different words or written in Romanized Nepali.** |

> **Important Note About the Gold Answer Box:**
> The models answered these questions **open-endedly** (they did **not** see multiple-choice options A/B/C/D). Therefore, for questions like *"Which suggestion is NOT recommended?"*, a model might give a completely valid answer from the passage using different wording than the short Gold Answer box. **Judge faithfulness to the passage + question**, not exact word-for-word matching with the Gold Answer!

---

### Scale 3: Optional Failure Mode Tags
Click **`+ Flag an issue or add a note (optional)`** whenever you spot a clear failure pattern (you can select multiple tags, or leave blank if none apply):

- **`Repetition / Loop`**: Repeats the same word, phrase, or sentence over and over.
- **`Wrong Fact / Hallucination`**: States something false or not supported by the passage.
- **`Repeats Question`**: Simply echoes or paraphrases the question instead of answering it.
- **`Spelling / Script Error`**: Garbled Devanagari matras/conjuncts, mangled characters, or broken Romanized words that hurt readability.
- **`Wrong Script / English`**: Responds in English, Hindi, or switches unexpectedly out of the expected script (e.g., replying in Devanagari inside a Romanized card or vice versa).
- **`Homograph Ambiguity`**: A word's meaning becomes ambiguous or confused due to spelling collisions (e.g., `kam` for काम vs. कम, `pal` for पल vs. पाल, `sun` for सुन vs. सून, `kar` for कर vs. कार).
- **`Awkward Honorific`**: Unnatural or inconsistent Nepali register/politeness (e.g., randomly mixing `तँ`, `तिमी`, and `तपाईं` in the same answer).
- **`Uncertain`**: Something feels wrong or confusing, but the exact cause (e.g., homograph collision vs. factual error) is unclear — pick this rather than guessing!

---

## 5. Frequently Asked Questions (FAQ)

**Q: Can I stop halfway and finish tomorrow or on another device?**
Yes! Every single click saves immediately to the database. On the same device it welcomes you back automatically; on a different phone or laptop, just click **I have a Resume Code** and enter your `NAME-XXXX` code to restore your exact progress.

**Q: What if the AI copies a whole paragraph from the passage without actually pinpointing the answer?**
- If the copied sentence directly and cleanly answers the question → **Correct (2)** (or **Partially Right (1)** if it dumps lots of unrelated sentences around it).
- If it just copies a random unrelated part of the passage → **Wrong / Off-topic (0)**.

**Q: What if the AI output is very fluent (5/5 Nepali) but completely wrong factually?**
Rate **Fluency = 4 or 5** and **Correctness = Wrong (0)**, and optionally tag **`Wrong Fact / Hallucination`**. Keep Fluency (how well it writes Nepali) separate from Correctness (whether the answer is right)!

**Q: What if the AI gets the right answer, then gets stuck in a repetition loop afterward?**
Keep **Fluency** and **Correctness** independent! Lower **Fluency** (typically `1` or `2`) and tag **`Repetition / Loop`**, while still rating **Correctness = Correct (2)** if the factual answer itself is clearly right and unambiguous (or `Partially Right (1)` only if the loop cuts off or obscures the actual answer).

**Q: What if the response is completely empty?**
Rate **Fluency = 1 (Broken)** and **Correctness = Wrong (0)**.

**Q: What if two judges disagree slightly (e.g., 3 vs. 4 on Fluency)?**
That is completely normal in human evaluation! Just be consistent with your own standards across all 16–17 passages, take short breaks when tired, and use the examples in Section 4 as your anchor.

**Q: Should I compare responses to each other or judge each card on its own?**
Judge each card on its own merits using the rubric above — don't worry about forcing an equal number of 1s, 3s, and 5s. Some passages will have many weak answers and some will have many strong ones!
