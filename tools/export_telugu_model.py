"""Turn AI4Bharat's Telugu speech model into the files PeakCut's speech library reads, and try it on real videos.

This is run once by whoever publishes (or sideloads) the Telugu model, not by people using PeakCut. PeakCut itself
only reads the finished archive this makes. It works like tools/export_arabic_model.py, with four differences:
the model is AI4Bharat's, not NVIDIA's; it is gated on Hugging Face; it is a Conformer (each output step is 4
sound frames, not 8), so its settings are read from the model instead of assumed; and although it was trained for
Telugu, it carries the word pieces and output layers of 22 Indian languages, and AI4Bharat's code picks Telugu's
when it decodes. PeakCut's speech library can't pick, so only Telugu's output layer and word list are exported:
a transcript can never come out in another language's letters.

  1. Get access: open https://huggingface.co/ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large while signed in
     and accept its conditions. Then make a read token at https://huggingface.co/settings/tokens.

  2. Make the model files (needs a separate Python 3.10 with AI4Bharat's copy of NVIDIA's NeMo toolkit, from 2024,
     with the PyTorch and Lightning of that time; Linux, WSL or Google Colab; a graphics card is not needed):
       pip install "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu
       pip install "nemo_toolkit[asr] @ git+https://github.com/AI4Bharat/NeMo.git@nemo-v2" "pytorch-lightning==2.4.0" \
                   onnx onnxruntime huggingface_hub
       HF_TOKEN=hf_... python tools/export_telugu_model.py export
     This writes sherpa-onnx-nemo-indicconformer-te-int8/ and sherpa-onnx-nemo-indicconformer-te-int8.tar.bz2,
     and prints the archive's fingerprint (SHA-256).

  3. Try it on a few Telugu videos or audio files (in PeakCut's own Python, with ffmpeg):
       python tools/export_telugu_model.py try sherpa-onnx-nemo-indicconformer-te-int8 vlog.mp4 interview.mp4 ...
     It prints what it heard, with the time of each word, so you can judge it by eye.

  4. Give it to PeakCut (any one of these):
       python -m studio.fetch_model te path/to/sherpa-onnx-nemo-indicconformer-te-int8.tar.bz2
       or in .env: PEAKCUT_ASR_MODEL_TE_URL=<https address or path of the archive>
                   PEAKCUT_ASR_MODEL_TE_SHA256=<the fingerprint printed in step 2>
       or copy the sherpa-onnx-nemo-indicconformer-te-int8 folder into PeakCut's data/models folder.

Only the "transducer" half of the model is kept: it is the same kind PeakCut already uses for English and Arabic.
The model is AI4Bharat's IndicConformer for Telugu, released under the MIT licence: it may be shared and used
commercially as long as the copyright and licence notice go with it, which the README inside the archive does."""
import argparse
import hashlib
import shutil
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_arabic_model import _add_meta, try_files  # noqa: E402  (the same steps as for Arabic)

SOURCE = "ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large"
NAME = "sherpa-onnx-nemo-indicconformer-te-int8"
FEATURES = 80          # what PeakCut's speech code feeds every model (studio/transcribe.py, feature_dim)

MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""

CREDIT = f"""---
license: mit
language:
- te
base_model: {SOURCE}
pipeline_tag: automatic-speech-recognition
tags:
- sherpa-onnx
- nemo
---

# Telugu speech model for PeakCut

Converted for sherpa-onnx from AI4Bharat's **IndicConformer for Telugu**
(https://huggingface.co/{SOURCE}), released by AI4Bharat under the MIT licence.
Please cite AI4Bharat's IndicVoices / IndicConformer work if you use it.

Changes: only the transducer (RNNT) branch was exported to ONNX and its weights were quantized to 8 bits,
following the sherpa-onnx recipe for NeMo hybrid models. Nothing was retrained.

## Licence (MIT), as it applies to the original model

{{notice}}
"""


def _fetch(token_dir: Path) -> tuple:
    """The .nemo file, downloaded with the token in HF_TOKEN, and the licence file it came with, if any."""
    from huggingface_hub import snapshot_download
    try:
        d = Path(snapshot_download(SOURCE, local_dir=str(token_dir)))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Couldn't download {SOURCE}: {e}\nIt is gated: accept its conditions on its Hugging Face page "
                         "while signed in, then set HF_TOKEN to a read token and try again.") from e
    nemo = sorted(d.rglob("*.nemo"))
    if not nemo:
        raise SystemExit(f"No .nemo file came with {SOURCE}. Files: {[p.name for p in d.rglob('*') if p.is_file()]}")
    lic = next((p for p in d.rglob("*") if p.is_file() and p.stem.upper() in ("LICENSE", "LICENCE")), None)
    return nemo[0], lic


def _is_telugu(piece: str) -> bool:
    return any("ఀ" <= ch <= "౿" for ch in piece)


def _telugu_pieces(model, vocab: list) -> list:
    """Telugu's word pieces, in the order of the numbers its own output layer gives them (0, 1, 2...).

    AI4Bharat's models list the pieces of 22 languages one after another (an "aggregate" tokenizer: Telugu's are a
    block of that list), and give each language its own final output layer: its pieces and the blank, numbered from
    0, with the blank last. Their decoding uses only Telugu's layer, feeds those same numbers back into the decoder
    and starts it empty, then turns the numbers into text with Telugu's own tokenizer. PeakCut's speech library
    works the same way (see _blank_starts_empty for the start), so the word list is Telugu's alone. A model with a
    single language keeps its whole list."""
    tok = model.tokenizer
    blocks, offsets = getattr(tok, "tokenizers_dict", None), getattr(tok, "token_id_offset", None)
    if not (blocks and offsets):
        return vocab
    if "te" not in blocks:
        raise SystemExit(f"The model's word list has no Telugu block. Its languages: {sorted(blocks)}")
    te, first = blocks["te"], offsets["te"]
    pieces = [te.ids_to_tokens([i])[0] for i in range(te.vocab_size)]
    if pieces != vocab[first:first + len(pieces)]:
        raise SystemExit("Telugu's own word list does not match its block of the shared list; not exporting.")
    print(f"The word list holds {len(blocks)} languages; Telugu's {len(pieces)} pieces are places {first} to "
          f"{first + len(pieces) - 1} of {len(vocab)}, numbered 0 to {len(pieces) - 1} by its own output layer.")
    telugu = sum(1 for x in pieces if _is_telugu(x))
    if telugu < len(pieces) * 0.8:
        raise SystemExit(f"Only {telugu} of Telugu's {len(pieces)} pieces contain Telugu letters: not exporting.")
    return pieces


def _telugu_joint(model, pieces: list):
    """Keep only Telugu's final output layer in the joint, so it is exported as a plain one: its pieces and the
    blank (len(pieces) + 1 scores), exactly what AI4Bharat's decoding uses for Telugu."""
    net = model.joint.joint_net
    last = net[-1]
    if isinstance(last, __import__("torch").nn.ModuleDict):
        if "te" not in last:
            raise SystemExit(f"The joint has no Telugu output layer. Its languages: {sorted(last.keys())}")
        net[-1] = last["te"]
        print(f"The joint has one output layer per language ({len(last)}); exporting Telugu's.")
    outs = net[-1].out_features
    if outs != len(pieces) + 1:
        raise SystemExit(f"The output layer gives {outs} scores, but there are {len(pieces)} pieces and the blank.")
    # AI4Bharat added a language_ids input to the joint (text, for training) but not to the list of inputs NeMo leaves
    # out when exporting, so the exporter tries to give it a size and fails. Leave it out, as NeMo does with the other
    # training-only inputs: the joint is then exported with the same two inputs as NVIDIA's models.
    joint = model.joint
    cls = type(joint)
    if "language_ids" in (cls.input_types.fget(joint) or {}):
        left_out = set(cls.disabled_deployment_input_names.fget(joint) or ()) | {"language_ids"}
        joint.__class__ = type(cls.__name__, (cls,), {"disabled_deployment_input_names": property(lambda self: left_out)})


def _blank_starts_empty(path: Path, n: int, pad: int) -> str:
    """Telugu's numbers go to the decoder as they are (0 to n-1), except the blank, n: PeakCut's speech library starts
    the decoder with it, where AI4Bharat's decoding starts it with nothing (the decoder's padding row, `pad`, all
    zeros). A lookup table in front of the decoder's word input makes the two the same."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(str(path))
    g = m.graph
    ints = (onnx.TensorProto.INT32, onnx.TensorProto.INT64)
    inp = next((i for i in g.input if "target" in i.name.lower() and "len" not in i.name.lower()
                and i.type.tensor_type.elem_type in ints), None)
    if inp is None:
        raise SystemExit(f"Couldn't find the decoder's word input among {[i.name for i in g.input]}.")
    mapped = inp.name + "_padded_start"
    for node in g.node:
        for i, x in enumerate(node.input):
            if x == inp.name:
                node.input[i] = mapped
    table = np.array(list(range(n)) + [pad], dtype=helper.tensor_dtype_to_np_dtype(inp.type.tensor_type.elem_type))
    g.initializer.append(numpy_helper.from_array(table, name="peakcut_decoder_numbers"))
    g.node.insert(0, helper.make_node("Gather", ["peakcut_decoder_numbers", inp.name], [mapped], axis=0,
                                      name="peakcut_blank_starts_empty"))
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    return inp.name


def _old_onnx_export(torch):
    """NeMo of 2024 calls torch.onnx.export the old way; a newer PyTorch switches to its new exporter, which needs
    onnxscript and does not understand NeMo's settings. Ask for the old one when that choice exists."""
    import functools
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        torch.onnx.export = functools.partial(torch.onnx.export, dynamo=False)


def export(out: Path):
    import nemo.collections.asr as nemo_asr
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    work = out / "full"
    shutil.rmtree(out, ignore_errors=True)
    work.mkdir(parents=True)
    _old_onnx_export(torch)
    nemo_file, lic = _fetch(out.parent / (NAME + "-source"))
    model = nemo_asr.models.ASRModel.restore_from(str(nemo_file), map_location="cpu")
    cfg = model.cfg

    # PeakCut gives every model 80 sound features, 16 000 times a second. Stop now rather than ship a model that
    # would hear noise.
    feats, rate = int(cfg.preprocessor.get("features", 0)), int(cfg.preprocessor.get("sample_rate", 16000))
    if feats != FEATURES or rate != 16000:
        raise SystemExit(f"This model wants {feats} features at {rate} Hz; PeakCut gives {FEATURES} at 16000 Hz.")
    sub = int(cfg.encoder.get("subsampling_factor", 4))     # 4 for a Conformer, 8 for a FastConformer
    print(f"Model: {type(model).__name__}, encoder {cfg.encoder.get('_target_', '?').rsplit('.', 1)[-1]}, "
          f"{feats} features, one output step every {sub} sound frames.")

    vocab = list(getattr(model.joint, "vocabulary", None) or [])
    if not vocab:
        raise SystemExit("The model has no single word list for its transducer half (a multi-language model?). "
                         "Use the Telugu-only model named above.")
    pieces = _telugu_pieces(model, vocab)
    with open(out / "tokens.txt", "w", encoding="utf-8") as f:
        for i, piece in enumerate(pieces):
            f.write(f"{piece} {i}\n")
        f.write(f"<blk> {len(pieces)}\n")              # the blank is last, as in Telugu's output layer
    starts = sum(1 for x in pieces if x.startswith("▁"))
    telugu = sum(1 for x in pieces if _is_telugu(x))
    print(f"Word list: {len(vocab)} pieces in the model, {len(pieces)} are Telugu's: {starts} start a word with '▁', "
          f"{telugu} contain Telugu letters.")
    if not starts:
        raise SystemExit("No piece starts with '▁'. PeakCut finds where words begin that way, so this model can't be used.")

    model.change_decoding_strategy(decoder_type="rnnt")
    model.eval()
    model.set_export_config({"decoder_type": "rnnt"})
    _telugu_joint(model, pieces)
    with torch.no_grad():
        model.encoder.export(str(work / "encoder.onnx"))
        model.decoder.export(str(work / "decoder.onnx"))
        model.joint.export(str(work / "joiner.onnx"))
    pad = int(getattr(model.decoder, "blank_idx", len(pieces)))
    if pad != len(pieces):                       # a shared list: the decoder's padding row is past every language's
        name = _blank_starts_empty(work / "decoder.onnx", len(pieces), pad)
        print(f"The decoder's '{name}' input: 0 to {len(pieces) - 1} as they are, the blank ({len(pieces)}) "
              f"as its empty start ({pad}), as in AI4Bharat's decoding.")

    normalize = cfg.preprocessor.get("normalize", "per_feature")
    _add_meta(work / "encoder.onnx", {
        "vocab_size": len(pieces),               # Telugu's pieces, without the blank
        "normalize_type": "" if normalize == "NA" else normalize,
        "pred_rnn_layers": model.decoder.pred_rnn_layers,
        "pred_hidden": model.decoder.pred_hidden,
        "subsampling_factor": sub,
        "model_type": "EncDecHybridRNNTCTCBPEModel",
        "version": "1",
        "model_author": "AI4Bharat",
        "url": f"https://huggingface.co/{SOURCE}",
        "comment": "Only the transducer branch is exported",
    })
    for part in ("encoder", "decoder", "joiner"):
        quantize_dynamic(model_input=str(work / f"{part}.onnx"), model_output=str(out / f"{part}.int8.onnx"),
                         weight_type=QuantType.QUInt8)
    shutil.rmtree(work)
    notice = lic.read_text(encoding="utf-8", errors="replace").strip() if lic else MIT
    (out / "README.md").write_text(CREDIT.replace("{notice}", notice), encoding="utf-8")
    if not lic:
        print("NOTE: the model came without a LICENSE file, so the README holds the MIT terms. Before publishing,\n"
              "      add AI4Bharat's copyright line from their repository at the top of that section.")

    archive = out.parent / f"{NAME}.tar.bz2"
    with tarfile.open(archive, "w:bz2") as t:
        t.add(out, arcname=NAME)       # PeakCut expects one folder named after the model inside the archive
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    print(f"Done: {out} ({size:.0f} MB), packed as {archive} ({archive.stat().st_size / 1e6:.0f} MB).\n"
          f"Fingerprint for .env:  PEAKCUT_ASR_MODEL_TE_SHA256={sha}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="make the model files and the archive")
    e.add_argument("--out", default=NAME)
    t = sub.add_parser("try", help="transcribe some files with the exported model")
    t.add_argument("folder")
    t.add_argument("files", nargs="+")
    a = p.parse_args()
    if a.cmd == "export":
        export(Path(a.out).resolve())
    else:
        try_files(Path(a.folder).resolve(), a.files)


if __name__ == "__main__":
    main()
