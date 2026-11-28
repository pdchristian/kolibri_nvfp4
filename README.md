# Kolibri 1.1 (NVFP4) mit vLLM auf DGX Spark

## Wo liegt was?

| Was | Pfad |
| --- | --- |
| Quantisiertes Modell (NVFP4, ca. 41 GB) | `~/kolibri_nvfp4/output_models/Kolibri-1.1_nvfp4_kv_fp8_cast/` |
| Original-Modell (FP8, Hugging-Face-Cache) | `~/.cache/huggingface/hub/models--Aleph-Alpha--Kolibri-1.1/` |
| vLLM-Umgebung (vLLM 0.33 + `aleph-alpha-inference`) | `~/dgx-spark-vllm/vllm_env/` |
| Startskript | `~/kolibri_nvfp4/serve_kolibri_nvfp4.sh` |
| GB10-Anpassungen für das Plugin | `~/kolibri_nvfp4/vllm_patch/sitecustomize.py` |
| Server-Log | `~/kolibri_nvfp4/vllm.log` |

## Server starten

```bash
cd ~/kolibri_nvfp4
nohup ./serve_kolibri_nvfp4.sh > vllm.log 2>&1 &
tail -f vllm.log        # warten auf "Application startup complete."
```

Der Start dauert einige Minuten. Beim allerersten Start kompiliert FlashInfer seine Kernel
(ca. 20 Minuten); danach kommen sie aus dem Cache.

Optionen über Umgebungsvariablen:

| Variable | Standard | Bedeutung |
| --- | --- | --- |
| `PORT` | `8000` | Port des Servers |
| `MAX_MODEL_LEN` | `262144` | maximale Kontextlänge in Token |
| `GPU_MEM_UTIL` | `0.80` | Anteil des (Unified) Memory für vLLM |

Beispiel: `PORT=8001 MAX_MODEL_LEN=65536 ./serve_kolibri_nvfp4.sh`

Wichtig: Das Skript setzt `PYTHONPATH` auf `vllm_patch/`. Ohne diese Anpassungen lehnt das
Plugin den GB10 ab. `vllm serve` deshalb nicht direkt aufrufen, sondern immer über das Skript.

## Testen

```bash
curl -s --noproxy '*' localhost:8000/health                 # 200 = bereit
python3 ~/kolibri_nvfp4/smoke_test.py                        # Tool-Call, langer Kontext, Tempo
```

Anfrage (OpenAI-kompatibel, Modellname `Kolibri-1.1-NVFP4`):

```bash
curl -s --noproxy '*' localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Kolibri-1.1-NVFP4",
  "messages": [{"role": "user", "content": "Erkläre kurz, was ein Mixture-of-Experts-Modell ist."}],
  "temperature": 1.0, "top_p": 0.99, "top_k": 128,
  "chat_template_kwargs": {"reasoning_effort": "low"}
}'
```

`reasoning_effort`: `low`, `medium`, `high` oder `none` (bzw. `"enable_thinking": false`).

## Server stoppen

```bash
pgrep -f "vllm serve"      # PID ermitteln
kill <PID>
```

Solange der Server läuft, ist kaum Speicher frei – vor einer neuen Quantisierung stoppen.

## Modell neu quantisieren

```bash
~/kolibri_nvfp4/quantize_kolibri_nvfp4.sh          # ca. 1,5 h, überschreibt das Modell
```
