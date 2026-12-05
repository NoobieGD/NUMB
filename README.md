# NUMB 1.1.2

**Noobie's Unethical Model Base** is a local Python app for training and chatting with your own text models.

## Open it

On Windows, double-click **Start-NUMB.cmd**. For Transformer training and chat, install 64-bit Python 3.10 or later and run **Install-NUMB-CPU.cmd** once. The app opens a browser window on this PC. Keep the console window open while you use it.

### Update on Windows

Close NUMB and finish any training runs, then double-click **Update-NUMB.cmd**. It checks GitHub for the latest release, verifies the standard ZIP checksum, and updates the app in place. It keeps trained models, chats, settings, and Local Assistant files. If your installation predates the updater, download the standalone CMD from GitHub Releases once and put it next to **Start-NUMB.cmd**.

On any platform with Python 3.10 or later, run this command from the folder.

```text
python start.py
```

**Privacy Mode** is on by default in **Settings**. It hides full paths while you are viewing the workspace, and redacts common identifiers in chat, logs, copied replies, and Markdown exports. Paths are visible when editing a folder field. This setting changes what is displayed and exported. It does not erase original chats, training data, or model weights, and it can miss identifying details in free text.

**NUMB Neural Model** is the default chat engine. **NUMB 1.1.2 Starter** is a two-layer GRU with tied input and output weights, subword tokenization, and about 269,000 parameters. It reused the previous NUMB model's tokenizer and input embeddings, then trained its own recurrent layers on about **4 MiB of source data**. The corpus combines original practical dialogue, human-written Dolly examples, and additional exercises. **Generate from model** uses the saved weights and input from this chat, with no external model or file search.

The Starter can handle some short, familiar requests, but still misses unfamiliar prompts and may return an irrelevant or factually wrong answer. An upgraded installation can still open its saved 1.1.1 Transformer. Its original weights stay in its model folder.

The English Starter checks the shape and word order of drafts before showing them. It can reject broken sentences, but the check does not verify facts, intent, or coherence on every prompt. **Always show a draft** still lets you inspect output the normal checks reject. See `tools/train_111.py` for the training stages and `tools/check_111.py` for a small prompt check that runs without retrieval or the Local Assistant.

Try a prompt with information that could never have been in the training data.

```text
Notes: Rowan left a silver map beside the window. Niko brought a green jacket.
Question: What color is Rowan’s map?
```

**Generate from model** uses saved weights, your message, and recent chat. For longer questions, the Starter can try a second view made from words in your prompt, then compare the drafts. It checks for transcript headers, repetition, and weak matches. A checkpoint trained on raw chat logs may still struggle to answer new questions. Choose **Generate with context** to bring in passages from the selected model’s files, or **Quote training passages** to read the original text.

## Choose an architecture

Open **Train → Neural → Architecture**. The size presets set the usual dimensions for each size. **Customize architecture** lets you override them before training.

| Choice | Starting design |
|---|---|
| GRU | Two recurrent layers with one compact state per layer |
| Transformer | Multihead causal attention and a cache of recent tokens |
| LSTM | Two recurrent layers with separate hidden and cell states |
| WaveNet-style CNN | Four gated causal convolution layers with dilated receptive fields |
| Selective state space | Two input-conditioned diagonal state layers with a batched scan |

Set width, layers, context length, vocabulary cap, dropout, and weight tying for any option. The Transformer also has attention heads, the CNN has kernel width, and the state-space model has state size per channel. This state-space model uses ordinary PyTorch operations. It does not import the Mamba package or load Mamba weights. [Mamba paper](https://arxiv.org/abs/2312.00752) · [WaveNet paper](https://arxiv.org/abs/1609.03499)

**Advanced training settings** includes learning rate warmup and cosine decay. Cosine decay needs a known step count. You can measure held-out loss, stop early, and keep the checkpoint with the best validation score. Starting fresh lets you choose any shape. Fine-tuning requires the same architecture and shape as the starting weights, and resuming preserves the original shape.

For multi-turn chat training, supply a UTF-8 `.jsonl` file with one conversation per line. Each subsequent assistant reply can learn from the earlier turns. Auto validation keeps a conversation on one side of the split.

```json
{"messages":[{"role":"user","content":"I need ideas for a cardboard box."},{"role":"assistant","content":"You could make a drawer organizer or a puppet stage."},{"role":"user","content":"Tell me how to make the stage."},{"role":"assistant","content":"Cut a window in the box and tape some paper curtains inside."}]}
```

## Local Assistant

Choose the **Windows + Local Assistant** ZIP in GitHub Releases to get the Qwen weights and llama.cpp runtime together. Extract the entire archive, then run **Start-NUMB.cmd**. The download includes the assistant, while Python and PyTorch installation follow the normal desktop setup instructions.

## Import a model from an older installation

Open **Models → Import an older model**. Choose one folder under the old installation's `.notai/models` directory. It should contain `model.json` and `corpus.sqlite3`, plus `latest.pt` for a Transformer. NUMB creates a new copy with its own ID and keeps the original files in place. The import keeps the saved corpus and available training state. Resume still needs the original training files. Import folders only from installations you trust.

The CLI equivalent is `python start.py import-model "path/to/saved-model"`. For a standalone weights file downloaded from a NUMB host, use `import-weights` instead.

### Using Local Assistant

Choose **Local Assistant** in the responder menu to use the optional pretrained **Qwen3.5-2B** engine on its own. It runs on your CPU through llama.cpp. **NUMB + Local Assistant editor** uses the selected Transformer to write a draft. Local Assistant revises that draft using relevant excerpts from the selected model’s training library. If only a weak match is available, the editor uses it as a style sample.

In the editor mode, **Maximum alteration** is saved separately for each model in your browser. **0%** displays the original draft. Higher values allow more word additions, deletions, and replacements. Capitalization and punctuation changes are free. If a revision exceeds the limit, NUMB tries once more and shows its original draft if the edit still cannot fit. Response details show the original draft, the measured changes, and any excerpts the editor was given.

The Windows Desktop copy includes the model. To set it up on another 64-bit Windows PC, run `python start.py install-assistant` from the project folder and restart NUMB. The installer downloads about 1.31 GB, verifies both checksums, and writes the files under **.notai/assistant**. Inference uses only a local connection. On other platforms, put a compatible `llama-server` executable at `.notai/assistant/runtime/llama-server` and the matching Q4_K_M weights at `.notai/assistant/assistant.gguf`.

Training with your files builds one of NUMB’s own models and a searchable library. The Local Assistant can use that library as context for a reply. Its pretrained weights do not change. Use **Grounded** to restrict matching to the selected model's corpus.

The first Local Assistant reply loads the model into memory. Higher effort permits extra generation for reasoning and checks more passages. Accuracy can still vary, particularly for complex prompts. The app asks for missing questions or text when it can identify a missing reference.

[Model card](https://huggingface.co/Qwen/Qwen3.5-2B) · [Quantized weights](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) · [Runtime](https://github.com/ggml-org/llama.cpp/releases/tag/b12973)

## Train on your own files

1. Put your text in **my-data** or any folder you choose. Subfolders are scanned automatically.
2. Open **Train**, choose **My text folders**, and enter one path per line or click **Add folder** once per folder. **Scan corpus** previews the inputs. Use separate **Validation folders** to measure Transformer validation loss on held-out text. Otherwise the automatic validation percentage splits the training collection.
3. Pick an engine and a size, then start the run. Training takes place in the local Python process. The browser shows step progress, elapsed time, an estimated time remaining, and loss by epoch for Transformer runs. A progress indicator stays visible when you switch to Chat. Open the saved model from **Train** or **Models**.
4. Open the saved model in **Chat**. Use **Generate from model** to test what it learned in its weights. Use **Generate with context** to let it consult training passages while writing.

Both splits accept plain text and .txt.gz directly. For a large archive, NUMB uses a prefix up to the per-file decompressed limit and up to 64 MiB total per split per run. **Scan corpus** identifies sampled files. The full multi-gigabyte archive is outside this trainer’s in-memory workflow.

For multi-gigabyte datasets, choose **My text folders**, select **Transformer**, and enable **Stream large text files from disk**. Streaming reads UTF-8 .txt and .txt.gz in bounded batches. Set both split limits to **0** for the full files. Add separate validation folders, choose **1 epoch**, and set **Steps / epoch** to **0** for one full pass. Streaming validates on the separate split, learns the initial tokenizer from a small training sample when starting from scratch, and keeps generated weights without building a search index for the full text. It checks for shared files between splits. Use separately prepared datasets to avoid duplicate content across different files.

Streaming saves a partial checkpoint every 1,000 batches. Resume re-reads the input to reach the last saved batch. A full pass over gigabytes of text can take a long time on CPU. A nonzero steps limit is useful for a short test run and reads only the first batches of each epoch.

**Train → Advanced training settings** lets you cap validation batches, validate and save less often, stop early when validation stops improving, or skip the search index for weights-only training. The best validation epoch and the last epoch are saved automatically. CUDA Auto uses fused AdamW. Choose Standard AdamW if your build cannot use the fused optimizer. Save a reusable training profile in **Settings**.

### Host a server

1. Run **Host-NUMB.cmd**. Enter the folder IDs shown in **Models**, separated by commas to share several. Enter a public name and a description, and choose whether to list the server, require a password, enable the guest room, allow weight downloads, and show message content on the console.
2. Share a guest URL printed in the console, or choose **Servers → Join** from a listed card. Each tab has its own model chats and sessions. The optional guest room lets guests talk to one another under temporary aliases.
3. Use **Download models** to get individual inference weights or a ZIP with every shared model. Password protected hosts require the password before downloads. Import an individual file on desktop with `python start.py import-weights numb-model-1.pt --name "My downloaded model"`. Refresh the Models view afterward.

**Guests on other networks:** answer Yes to **Create an Internet link** in `Host-NUMB.cmd` and share the HTTPS URL it prints. The wizard generates a password if you press Enter, unless you explicitly choose open access. Keep the host running while guests use it. Windows x64 downloads a checksum-verified Cloudflare client when needed. Other platforms can use `cloudflared` on PATH. The temporary link changes when you restart hosting. [Cloudflare Quick Tunnel documentation](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

A brand-new link can take time to resolve on some DNS providers. If a browser says it cannot find the address, keep the host running and retry the same link. Restarting creates a different address.

From a terminal, use `Host-NUMB.cmd --models starter-neural-112 --internet`. If your network blocks the default TCP tunnel, try `--tunnel-protocol quic`. The tunnel requires outbound port 7844. [Cloudflare firewall requirements](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/configure-tunnels/tunnel-with-firewall/)

**Always show a draft** is available in desktop chat settings and in the guest interface. It allows unverified generated drafts and retries if the Transformer initially produces no readable text. Connection and hardware failures still display an error.

**Public listing** makes the card discoverable. **Unlisted** keeps it off the directory and guests can still use the link. A password controls access independently. The default launcher binds locally. For LAN access, enable local network binding. LAN hosting with a password requires a TLS certificate and private key. For internet access, use an HTTPS reverse proxy or tunnel that forwards requests to the local guest port and preserves the public Host and Origin. Enter its public HTTPS origin in the wizard. Keep the host running while guests use it.

Listed servers in the same workspace show up automatically. For discovery across machines, run **Host-NUMB-Directory.cmd** on a reachable machine behind an HTTPS reverse proxy, give the publishing key to the hosts you trust, and configure its URL on the hosts and in **Servers**. The directory receives only listing metadata and drops stale entries after 35 seconds. This release has no hosted global directory.

The guest server never opens your training files, search indexes, chats, profiles, or Local Assistant. It does not record guest IPs in its console logs. Its optional message logs redact common addresses, phone numbers and credentials. Redaction can miss names and other identifying details. Host or download only checkpoints trained on material you can share. A reverse proxy or tunnel may have its own access logs.

### Phone browser

[NUMB Mobile](https://NoobieGD.github.io/NUMB-mobile/) trains a smaller neural model in the phone’s browser. It saves through IndexedDB and does not send files to the desktop trainer. [Mobile source](https://github.com/NoobieGD/NUMB-mobile)

The **Starter Library** includes original conversation examples, everyday explanations, stories, short writing tasks, and a filtered set of human-written Databricks Dolly 15K examples. **Seabriar Field Station** includes a fictional station handbook and sample questions. **Starter Library + my folders** combines starter examples and custom material. [Dataset attribution](presets/DOLLY-DATA.md)

NUMB reads UTF-8, UTF-16, UTF-32 with a BOM, Windows-1252 in recognized text formats, and readable UTF-8 files with unfamiliar extensions. Plain text, Markdown, HTML, source code, and logs can all be imported. PDFs, Word documents, images, archives, binary files, duplicate content, and hidden files are skipped. Export document text to plain text first. The default per-file cap is 8 MiB and can be changed in Train. The folder scan and training lists use memory in proportion to corpus size.

Plain prose teaches continuation. Add pairs like these to teach a Transformer how to respond to ordinary instructions.

```text
System: You are a friendly field guide. Write plainly.

User: Hey, when does the ferry run, and where should I wait?
Assistant: The ferry leaves at 10:30 and 14:15. Meet at the visitor deck.

User: Can you remind me where I wait for the return ferry?
Assistant: Look for the yellow windsock at the quay.
```

You can use `Q:` and `A:` for FAQs. Put unrelated prose in a separate file for the cleanest parsing. Use several differently worded examples of a task when you want the model to handle paraphrases.

A `.jsonl` file can also contain one object per line with `prompt` and `answer` fields. An optional `aliases` list supplies alternate phrasings of the same request. NUMB learns those phrasings for prompt matching and also uses them as examples when you train a Transformer.

### Train a Discord chat model

Put the Discord export in a training folder. In **Train → My text folders**, leave **Stream large text files from disk** off and choose **Discord reply pairs**. This mode reads exports with headers like `[DD/MM/YYYY HH:MM] name: message`. It teaches the Transformer to reply to nearby turns from a different speaker, with timestamps, speaker names, and service messages left out. It holds out whole conversation blocks for automatic validation.

Select **Apply Discord training settings** to use **Small**, **CPU**, **4 threads** when available, **batch 64**, **5% validation**, and **steps per epoch 0** (all pairs). The button respects your selected starting weights. **Fine-tune NUMB Starter** uses 12 epochs at 0.0004. **Random weights** uses 18 epochs at 0.0008. The training corpus is your Discord folder in either case. Chat uses the checkpoint with the lowest validation loss. **Resume** continues from the latest epoch.

To try the trained weights, select that model in **Chat**, choose **NUMB Transformer**, and use **Generate from model**. Test questions outside the export. Adjacent messages are approximate reply pairs, and a short Discord log offers little coverage for general instructions.

## Pick an engine and a size

| Engine | Training | Reply generation |
|---|---|---|
| Statistical | Python and SQLite. A single pass counts sequences of words and punctuation. Multiple workers split the corpus across CPU processes. | Looks up text passages and samples a variable-order language model. Ready to use without installing packages. |
| Transformer | Train a decoder from random weights or fine-tune the bundled Small model. NUMB implements byte-pair tokenization, attention blocks, training, and decoding. PyTorch provides tensors, gradients, and compute. | Generates tokens conditioned on your prompt, system instruction, recent turns, and optional source context. Its learned pointer can reproduce specific details from context. |

| Size | Statistical history | Transformer context | Maximum Transformer parameters |
|---|---:|---:|---:|
| Tiny | 2 tokens | 144 tokens | 179,009 |
| Small | 3 tokens | 192 tokens | 510,913 |
| Oeuvre | 4 tokens | 256 tokens | 3,050,689 |
| Ode | 5 tokens | 384 tokens | 10,745,281 |
| Parable | 6 tokens | 512 tokens | 39,927,297 |

The Transformer’s learned vocabulary can be smaller than its cap. Begin with **Tiny** or **Small** when testing your dataset. **Parable** is the largest architecture and requires more useful examples and compute to make good use of its capacity. Check the Models view for the exact saved parameter count.

### PyTorch for generation and training

Install a PyTorch build for your version of Python and your hardware using the [official PyTorch installer selector](https://pytorch.org/get-started/locally/). Restart NUMB afterward. **Auto** tries available accelerators before CPU. You can also select a device explicitly in Train. The CPU thread count controls PyTorch’s parallel compute. On compatible CUDA devices, the bfloat16 checkbox enables mixed precision.

Transformer settings include additional epochs, learning rate, batch size, validation percentage, steps per epoch, CPU threads, and training seed. The app draws training and held-out validation loss after each completed epoch. **Resume** uses the latest completed epoch, its optimizer state, and the original corpus and validation split. You can change the learning rate, device, and additional epoch count on resume. **Stop run** saves work through the most recent completed epoch and ends the current run at the next safe point.

For a Small model, **Starting weights → Fine-tune NUMB Starter** initializes a new copy with the bundled decoder and tokenizer. It updates that copy using your files and saves an independent checkpoint. Random weights remain available for all five sizes. The statistical engine and passage lookup can still run with Python alone.

## Chat controls

The **Responder** menu selects what writes the answer. **NUMB Transformer** uses the trainable model. **Smart** uses the Local Assistant for open-ended suggestions and when NUMB cannot produce a relevant draft. **Local Assistant** is the direct choice for general questions. The **Model and training files** menu selects a checkpoint or reference library. Replies from the Local Assistant appear as it writes them. NUMB shows its progress while it checks drafts and publishes the selected answer afterward.

- **Generate with context** looks for a useful reference and gives it to the Transformer along with the prompt. References appear in the response details.
- **Generate from model** decodes a reply using the selected generator, prompt, and conversation.
- **Use selected files as context** looks for useful references in the selected model’s files before generating.
- **Find reference context** controls lookup in modes that use files. **Auto context** looks for strong matches. **Closest match** can include weaker matches from the selected model’s files. Response details label weak matches.
- **Quote training passages** shows excerpts and their sources directly.
- **Effort** changes passage search and draft budgets at any model size. With the Local Assistant, High and Max enable extra reasoning before the reply. You can inspect reference passages, see the seed and search counts, and recall a seed.
- **System prompt** conditions Transformer generation. Corpus replies and statistical generation apply simple supported cues such as “one sentence,” “use bullets,” or `Start each answer with "Field note:"`. Save a voice profile to reuse a prompt.
- **Sampling & context** lets you set temperature, top K, maximum reply size, a seed, and whether to use recent conversation. The reply limit is a token cap for the Generator and an approximate text length for corpus answers.
- **Conversations** appear in the sidebar. Copy individual replies or export a whole chat as Markdown with its source paths.

The bundled decoder is a small experimental language model. It performs best on short questions and concrete context. Longer explanations, unfamiliar instructions, and open-ended questions can produce incomplete or inaccurate text. Larger, more broadly trained models require substantially more data and compute.

## Terminal commands

```text
python start.py hardware
python start.py install-assistant
python start.py chat "Can you help me plan a study session?" --chat-engine assistant
python start.py scan --preset custom --folder "C:\path\to\text"
python start.py train --engine statistical --size Oeuvre --preset custom --folder "C:\path\to\text" --workers 4
python start.py train --engine transformer --size Tiny --device cpu --epochs 8 --lr 0.0008 --workers 4
python start.py train --engine transformer --size Small --initialization starter --preset custom --folder "C:\path\to\text" --epochs 4 --lr 0.0004
python start.py models
python start.py chat "Can you help me repot a houseplant?" --effort High
python start.py train --resume MODEL-ID --epochs 4 --lr 0.0004
```

Use `python start.py --help` or `python start.py train --help` for the flags. Use `--home PATH` before the command to select a separate workspace.

The browser connects to `127.0.0.1`. Training and inference run on your computer. Conversation history, voice profiles, corpus indexes, and checkpoints stay in **.notai** by default. Keep or back up this folder to retain them. Generated replies appear as plain text in the local UI.
### Windows GPU without CUDA

Open **Settings → GPU and compute** to see the GPUs detected by this Python environment and select a device and adapter for Transformer chat. You can set CPU threads and enable or disable CPU retry. Each Transformer reply shows the device it actually used. **Train** has a separate device and adapter selection, with bfloat16 and TF32 controls for compatible CUDA GPUs. Training uses the requested backend or reports an error.

The **Windows GPU** ZIP includes a portable Python environment with PyTorch 2.4.1 and Microsoft DirectML. Extract the entire ZIP and run **Start-NUMB-GPU.cmd**. No separate Python or GPU backend install is needed to try DirectML on a supported Windows x64 PC. If Windows reports missing Microsoft Visual C++ DLLs, install the [Microsoft Visual C++ x64 Redistributable](https://aka.ms/vc14/vc_redist.x64.exe).

Run **Install-NUMB-GPU.cmd** to view the graphics adapter and installed driver, open official driver downloads or Windows Update, and install a backend. The menu fetches NVIDIA CUDA or Intel XPU builds of PyTorch on demand into separate environments. AMD and other compatible DirectX 12 devices can use the bundled DirectML backend. The GPU launcher tests each installed backend before choosing CUDA, XPU, or DirectML in that order. Use `Start-NUMB-GPU.cmd --check` to test without launching.

GPU display drivers are system software. Install your PC maker's recommended driver, Windows Update's driver, or the appropriate official [NVIDIA](https://www.nvidia.com/drivers/), [AMD](https://www.amd.com/en/support/download/drivers.html), or [Intel](https://www.intel.com/content/www/us/en/support/detect.html) driver. Check [PyTorch CUDA builds](https://pytorch.org/get-started/previous-versions/) or [supported Intel GPUs](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) before selecting a backend.

On Windows, open **Start-NUMB-GPU.cmd** and keep **Training device → Auto**. The launcher checks installed Python environments for working CUDA, Intel XPU, and DirectML backends, then starts NUMB with the best available option in that order. It uses port **8766** by default. Install a compatible PyTorch GPU build in `.venv` or follow the DirectML setup below if none is detected.

To set up that environment on another PC, use Python 3.12 to create a virtual environment named `.directml` in the NUMB folder. Install `torch-directml` using that environment’s Python. DirectML runs in float32 for NUMB. The **Intel GPU (XPU)** choice is for hardware supported by an XPU-enabled PyTorch build.

- [Microsoft’s DirectML and PyTorch setup](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-pytorch-windows)
- [PyTorch’s Intel XPU prerequisites](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
