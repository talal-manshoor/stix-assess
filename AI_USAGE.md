# AI usage

The brief encourages using AI assistants, and I used them a lot. Below is what I used, what for, and roughly how much of the code came from them. I have run all of the code myself and I can explain any line of it.

## Tools

- Gemini voice agent: before writing any code I talked through the assignment with it, to plan the work and make sure I understood each part of the problem.
- Claude (claude.ai): my main assistant. I used it to discuss approaches, draft code that I pasted in and ran one step at a time, draft labels for Part B, and draft the memo text and diagram.
- Claude Code: for the mechanical repo cleanup at the end (moving files, .gitignore, requirements.txt, trimming evaluate.py), working from a written plan.
- Qwen on vLLM, self-hosted: this is the model being tested in Part B, not a coding assistant.

## How much of the code is AI-written

I'd estimate Claude wrote the first draft of about 70 to 80% of the code. I worked in small steps. For each one I decided what we were doing next, pasted the code in, ran it, fixed what broke, and asked for changes when the output wasn't right. Some pieces started from my own code. The Qwen client, for example, is adapted from an LLM client I had already written.

## Part by part

Part A. Claude drafted most of the modules, notebooks and evaluation code. I chose what to try and in what order: rolling-origin evaluation, block bootstrap with several seeds, feature ablation, XGBoost. I ran every experiment, kept each one on its own git branch, and decided what made it into the final result.

Part B. The first problem was data. CFPB no longer publishes complaint narratives in its API, export or bulk file, and Claude helped me work that out from the files I'd downloaded. I moved to a public mirror, then wanted to be sure the data was real, so I checked my 500-row sample against the official bulk file. 479 rows matched exactly and the other 21 differed only in company name. For the pipeline, I wanted EDA done before deciding on a taxonomy, reason fields in the output schema, and full token and latency telemetry. Claude drafted the schema, prompt, guards, retries and runner, and I ran all 500 complaints on my own vLLM server.

The labels need a clear note. Claude drafted the 56 gold labels, each with a written reason. I went through all 56 one by one and didn't change any, because I agreed with them. Claude also labelled all 500 complaints using the same rules. Those 500 are LLM-judge reference labels, not ground truth, and I only use them as a scale check. Every headline metric comes from the 56 I reviewed.

Part C. I chose to productionise Part B, sketched the architecture flow on paper, and set the five rollout phases. Claude turned that into the memo text, the diagram and the PDF layout. I took out assumptions about country and language that the brief never makes, and I cut detailed infrastructure sizing, since that should come from PayGuard's own requirements.

## How I checked the work

I ran everything myself, and every number in the README and memo comes from my own runs. I checked the AI-drafted logic against actual outputs, such as label counts, confusion matrices and the sample check against the official file. Before publishing, I removed internal details like my private server address.

## Limitations

The gold labels started as Claude's draft, so my review may be anchored on them. That makes the agreement between the reference labels and the gold set partly circular, and I treat it as a consistency check rather than proof. The retry, repair and fallback paths were only tested with mocked failures. In the real run all 500 outputs were valid on the first try, so those paths never ran.
