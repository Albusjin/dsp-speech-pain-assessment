"""V9 summaries use V8 paired estimators, with the seven-branch reference fixed."""
from src.models.fusion import require
from src.models.fusion_v8_stats import summarize


def paired(data, smoke):
    require(set(data.model) >= {"seven", "plus_lora"} and
            not set(data.model).intersection({"lora", "lora_dsp"}), "models")
    mapped = data.assign(model=data.model.replace({"seven": "lora", "plus_lora": "lora_dsp"}))
    result = summarize(mapped, smoke)
    result["metrics"]["seven"] = result["metrics"].pop("lora")
    for k in ("metrics", "contrasts"):
        result[k]["plus_lora"] = result[k].pop("lora_dsp")
    result.update(reference="seven", primary="plus_lora minus seven, cold_auc")
    return result
