# Media in Anvil-LLM (v1.5.7)

## Image prompt modes

Settings → Multi-Modal Engines → **Image Generation**.

| Mode | What happens |
| --- | --- |
| **Original** (default) | Your prompt is sent exactly as typed. |
| **Enhanced** | The loaded chat model rewrites your idea into a detailed Stable Diffusion prompt, then the image is generated. |
| **Advanced** | **Rewrite prompt** shows the detailed version first. Edit it, then **Generate**. |

**Prompt enhancement on/off** is a master switch: when it is off, every prompt (test box and API) is sent unchanged.

Enhancement uses the first running LLM server that is not an embedding server. Nothing leaves your machine.

### API

`POST /v1/images/generations` follows **API prompt mode** (default **Original**) for txt2img, so Boris, Open WebUI and other clients see no change. A single txt2img request can override it. img2img and `POST /v1/images/edits` always send the prompt unchanged:

```json
{"prompt": "a cosy workshop", "prompt_mode": "enhanced"}
```

`data[].revised_prompt` is the prompt that was actually rendered.

## Image model picker

The **Image model** list shows every diffusion model in your library with its architecture and the files it needs:

- ✓ found / in use
- ✗ missing, with a **Download** button (and **Download all missing**)

**Use this model** points the built-in engine at the model and wires in the companions it finds. Example: `Qwen-Image-2512-Q3_K_M.gguf` needs the *Qwen-Image VAE* (`--vae`) and a *Qwen2.5-VL 7B* text encoder (`--llm`). When a download finishes, the picker re-selects the model so the new file is used.

If an image server (Servers tab) is running, it serves image requests. The picker then sets the fallback used when no image server runs.

## img2img

In the test box, choose a source picture (PNG/JPEG/WebP/BMP, 20 MB max). Open **img2img Options** to set **Strength** (default `0.45`). txt2img and img2img keep separate saved options:

- **Subtle 0.30** stays close to your picture
- **Balanced 0.45** is the default
- **Creative 0.65** follows the prompt more

**Match source aspect ratio** is on by default, so the output keeps the picture's shape unless you pick a size. The long side is fitted to at most 1024 px. img2img always uses your prompt as typed.

API (OpenAI-style):

```bash
curl -s http://anvil/v1/images/edits \
  -F image=@photo.jpg -F prompt="the same street in deep snow" -F strength=0.6 -F steps=20
```

or JSON: `{"prompt": "...", "image": "data:image/png;base64,...", "strength": 0.6}`.

`/v1/images/generations` also accepts `init_image` + `strength`.

Edit models (names containing *Edit* or *Kontext*) use stable-diffusion.cpp `--ref-image` instead of `--init-img`. Force it with `"image_mode": "reference"` or `"init"`.

## Your own Piper voices

Text-to-Speech → **Upload your own Piper voice**. Choose the `.onnx` model and its `.onnx.json` config (same name, e.g. `en_GB-myvoice-medium.onnx` + `en_GB-myvoice-medium.onnx.json`).

Before anything is installed, Anvil checks:

- the ONNX header
- that the config is JSON with `audio.sample_rate`, a `phoneme_id_map` and a valid `num_speakers`
- the size (256 KB – 400 MB)

The upload is chunked, so large "high" voices get past the 64 MB nginx limit. Uploaded voices appear in the Voice list marked *uploaded* and can be deleted.

## Making an audiobook

1. Save the book as plain text, one file per chapter.
2. Split each chapter into paragraphs (4,096 characters max per request) and call:
   ```bash
   curl -s http://anvil/v1/audio/speech -H 'Content-Type: application/json' \
     -d '{"input": "It was a bright cold day in April…", "voice": "en_GB-alan-medium", "response_format": "wav"}' -o 0001.wav
   ```
3. Join the clips: `printf "file '%s'\n" 0*.wav > list.txt && ffmpeg -f concat -safe 0 -i list.txt -c copy chapter01.wav`.
4. Convert to MP3/M4B: `ffmpeg -i chapter01.wav -c:a aac -b:a 64k chapter01.m4a`.
5. If **Settings → Generated Content → keep /v1 output** is on, every clip is also kept there. If a long run stops, nothing is lost.

## Training your own Piper voice

1. **Record:** 1–3 hours of one speaker, in a quiet room, as mono WAV at 22,050 Hz. Use short clips (2–15 s).
2. **Transcribe:** write `metadata.csv` with one `clip_id|exact text` line per clip.
3. **Pre-process and fine-tune:** use Piper's trainer (`piper_train`, from the rhasspy/piper repository), starting from an existing checkpoint of the same language and quality. Fine-tuning needs much less audio and time than training from scratch. A GPU is strongly recommended.
4. **Export:**
   ```bash
   python -m piper_train.export_onnx lightning_logs/version_0/checkpoints/last.ckpt en_GB-myvoice-medium.onnx
   cp training_dir/config.json en_GB-myvoice-medium.onnx.json
   ```
5. **Upload** both files in Text-to-Speech.

Only clone a voice you have permission to use.

## Generated content

Settings → Advanced → **Generated Content** shows how much space images, audio, scripts and files use under `data/generated/`.

- **Clear** one type, or **Clear all**.
- **Size limit**: default 2 GB, 0 = none. When the limit is reached, the oldest items go first.
- **Delete items older than N days**: default 30, 0 = never.
- Auto-purge runs after every save and once an hour.
- Untick **Also keep images and speech made through /v1** to keep only test-box output.
