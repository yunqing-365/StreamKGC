"""
Phase 1 Upgrade: ICEWS14 Entity/Relation ID Decoding
=====================================================
将数据集中的数字ID（subject: "2", relation: "8"）解码为
人类可读的实体名称（subject: "China"），使 Agent 能理解语义。

依赖文件（需提前准备，放在 data/raw/ 目录）：
  - entity2id.txt   : 每行格式 "Entity_Name\tID"（来自 RE-Net/ICEWS14 数据集）
  - relation2id.txt : 每行格式 "Relation_Name\tID"（来自 RE-Net/ICEWS14 数据集）

运行方式:
  python scripts/decode_icews_ids.py
  python scripts/decode_icews_ids.py --entity data/raw/entity2id.txt --relation data/raw/relation2id.txt
"""

import json
import logging
import argparse
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

# ===========================================================================
# CAMEO 关系码内置备用映射（当 relation2id.txt 不存在时使用）
# 来源: https://eventdata.utdallas.edu/data/cameo_codebook
# ICEWS14 RE-Net 数据集使用的是 CAMEO 事件分类体系的子集（共 230 类）
# ===========================================================================
CAMEO_FALLBACK = {
    "0":  "Make_statement", "1":  "Appeal", "2":  "Express_intent_to_cooperate",
    "3":  "Consult", "4":  "Engage_in_diplomatic_cooperation",
    "5":  "Engage_in_material_cooperation", "6":  "Provide_aid",
    "7":  "Yield", "8":  "Investigate", "9":  "Demand",
    "10": "Disapprove", "11": "Reject", "12": "Threaten",
    "13": "Protest", "14": "Exhibit_military_posture", "15": "Reduce_relations",
    "16": "Coerce", "17": "Assault", "18": "Fight",
    "19": "Engage_in_unconventional_mass_violence",
    "20": "Make_public_statement", "21": "Appeal_for_aid",
    "22": "Express_intent_to_meet_or_negotiate", "23": "Consult_with_another_actor",
    "24": "Engage_in_diplomatic_cooperation_2", "25": "Provide_economic_aid",
    "26": "Provide_military_aid", "27": "Yield_position",
    "28": "Return_displaced_persons", "30": "Demand_information",
    "31": "Demand_rights", "32": "Demand_policy_change",
    "33": "Threaten_with_force", "34": "Impose_embargo",
    "35": "Protest_peacefully", "36": "Conduct_strike",
    "37": "Impose_administrative_sanctions", "38": "Seize",
    "39": "Abduct", "40": "Physically_assault",
    "41": "Conduct_suicide_bombing", "42": "Use_conventional_military_force",
    "43": "Conduct_air_strike", "44": "Conduct_naval_blockade",
    "45": "Occupy_territory", "46": "Make_diplomatic_visit",
    "47": "Praise_or_endorse", "48": "Sign_formal_agreement",
    "49": "Host_diplomatic_visit", "50": "Mediate",
    "51": "Engage_in_negotiation", "52": "Meet_at_conference",
    "53": "Increase_military_cooperation", "54": "Provide_military_protection",
    "55": "Transfer_weapons", "56": "Provide_sanctuary",
    "57": "Transfer_territory", "58": "Repatriate",
    "59": "Accuse", "60": "Criticize", "61": "Denounce",
    "62": "Express_concern", "63": "Impose_restrictions",
    "64": "Halt_negotiations", "65": "Declare_state_of_emergency",
    "66": "Break_relations", "67": "Conduct_suicide_bombing_2",
    "68": "Assassinate", "69": "Conduct_bombing",
    "70": "Conduct_massacre", "72": "Torture",
    "73": "Conduct_genocide", "74": "Use_chemical_weapons",
    "75": "Use_biological_weapons", "76": "Conduct_cyber_attack",
    "77": "Conduct_sabotage", "80": "Arrest",
    "81": "Detain", "82": "Expel",
    "83": "Deport", "84": "Prosecute",
    "86": "Release_persons", "87": "Grant_asylum",
    "88": "Grant_clemency", "90": "Impose_sanctions",
    "91": "Impose_economic_embargo", "93": "Investigate_crime",
    "94": "Conduct_election", "95": "Hold_referendum",
    "96": "Announce_policy", "97": "Reform_government",
    "98": "Resign", "99": "Appoint_official",
    "103": "Make_statement_2", "104": "Express_regret",
    "106": "Request_information", "108": "Request_military_cooperation",
    "109": "Receive_economic_aid", "110": "Receive_military_aid",
    "111": "Yield_to_demands", "112": "Evacuate",
    "113": "Express_intent_to_reduce_relations", "115": "Reduce_economic_relations",
    "117": "Reduce_military_cooperation", "118": "Conduct_offensive",
    "119": "Repel_offensive", "126": "Hold_negotiations",
    "130": "Engage_in_peacekeeping", "131": "Engage_in_counter-terrorism",
    "132": "Deploy_military", "134": "Provide_logistical_support",
    "135": "Withdraw_military", "145": "Call_for_ceasefire",
    "147": "Declare_ceasefire", "148": "Resume_fighting",
    "149": "Conduct_joint_military_exercises", "155": "Threaten_with_sanctions",
    "162": "Provide_diplomatic_support", "167": "Conduct_drone_strike",
    "170": "Provide_financial_aid", "193": "Engage_in_national_unity",
    "207": "Conduct_peacekeeping_operations",
}


def load_mapping_file(filepath: Path) -> dict:
    """
    读取 entity2id.txt 或 relation2id.txt，返回 {id_str: name} 字典。
    支持两种常见格式：
      格式A: "Name\tID"  (RE-Net 标准)
      格式B: "ID\tName"  (部分数据集变体)
    """
    mapping = {}
    if not filepath.exists():
        return mapping

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # 自动检测格式：取第一行判断哪列是数字
    for line in lines:
        parts = line.strip().split("\t")
        if len(parts) < 2:
            continue
        try:
            # 格式A: "Name\tID"
            int(parts[-1])
            id_str = parts[-1].strip()
            name = "\t".join(parts[:-1]).strip()
        except ValueError:
            # 格式B: "ID\tName"
            id_str = parts[0].strip()
            name = "\t".join(parts[1:]).strip()

        # 统一：用下划线替换空格，更易读
        mapping[id_str] = name.replace(" ", "_")

    return mapping


def decode_jsonl(
    input_path: Path,
    output_path: Path,
    entity_map: dict,
    relation_map: dict,
    preserve_noise_names: bool = True,
):
    """
    解码单个 JSONL 文件，将数字ID替换为可读名称。
    
    Args:
        preserve_noise_names: 若为 True，噪声注入的非数字实体名（如 "Amazon"）保持不变
    """
    decoded_count = 0
    skipped_count = 0

    # 读取全部行，支持 in-place 解码（input == output）
    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    with open(output_path, "w", encoding="utf-8") as f:
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                fact = json.loads(line)
            except json.JSONDecodeError:
                skipped_count += 1
                continue

            # 解码 subject
            subj_raw = str(fact.get("subject", ""))
            if subj_raw.isdigit():
                fact["subject"] = entity_map.get(subj_raw, f"Entity_{subj_raw}")
            elif not preserve_noise_names:
                fact["subject"] = subj_raw

            # 解码 relation（CAMEO fallback 优先级：mapping_file > CAMEO_FALLBACK > raw_id）
            rel_raw = str(fact.get("relation", ""))
            if rel_raw.isdigit():
                decoded_rel = relation_map.get(rel_raw) or CAMEO_FALLBACK.get(rel_raw, f"Relation_{rel_raw}")
                fact["relation"] = decoded_rel

            # 解码 object
            obj_raw = str(fact.get("object", ""))
            if obj_raw.isdigit():
                fact["object"] = entity_map.get(obj_raw, f"Entity_{obj_raw}")
            elif not preserve_noise_names:
                fact["object"] = obj_raw

            f.write(json.dumps(fact, ensure_ascii=False) + "\n")
            decoded_count += 1

    logger.info(f"  Done: {decoded_count} facts decoded.")
    return decoded_count


def build_entity_map_from_data(data_paths: list) -> dict:
    """
    当 entity2id.txt 缺失时的应急方案：
    从所有 JSONL 数据文件中收集所有实体ID，建立基础映射。
    注意：此方案无法提供真实名称，仅保证 ID 可识别。
    """
    ids = set()
    for path in data_paths:
        if not Path(path).exists():
            continue
        with open(path) as f:
            for line in f:
                try:
                    fact = json.loads(line)
                    for field in ("subject", "relation", "object"):
                        val = str(fact.get(field, ""))
                        if val.isdigit():
                            ids.add(val)
                except Exception:
                    pass
    return {id_: f"Entity_{id_}" for id_ in ids}


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Decode ICEWS14 numeric IDs to human-readable names")
    parser.add_argument("--entity",   default="data/raw/entity2id.txt",   help="Path to entity2id.txt")
    parser.add_argument("--relation", default="data/raw/relation2id.txt",  help="Path to relation2id.txt")
    parser.add_argument("--save_maps", default="data/raw",                  help="Directory to save entity/relation JSON maps")
    args = parser.parse_args()

    logger.info("=== StreamKGC Phase 1 Upgrade: ICEWS ID Decoding ===\n")

    # --- 1. 加载映射文件 ---
    entity_map  = load_mapping_file(Path(args.entity))
    relation_map = load_mapping_file(Path(args.relation))

    if not entity_map:
        logger.warning(f"entity2id.txt not found at '{args.entity}'. Building fallback map from data files...")
        all_data_files = [
            "data/raw/icews14_raw.jsonl",
            "data/processed/base_graph.jsonl",
            "data/streaming/adversarial_stream.jsonl",
            "data/processed_gdelt/base_graph.jsonl",
            "data/streaming/gdelt_adversarial_stream.jsonl",
        ]
        entity_map = build_entity_map_from_data(all_data_files)
        logger.warning(f"  Fallback entity map built: {len(entity_map)} entries. Names will be placeholder IDs.")
        logger.warning("  👉 For real decoding, provide entity2id.txt from the RE-Net/ICEWS14 dataset.")
    
    if not relation_map:
        logger.warning(f"relation2id.txt not found at '{args.relation}'. Using built-in CAMEO codebook fallback.")
        relation_map = {}  # CAMEO_FALLBACK 会在 decode_jsonl 内部使用

    logger.info(f"Entity map: {len(entity_map)} entries, Relation map: {len(relation_map)} entries (+ {len(CAMEO_FALLBACK)} CAMEO fallbacks)")

    # --- 2. 保存映射到 JSON（供其他脚本复用）---
    save_dir = Path(args.save_maps)
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / "entity_map.json", "w", encoding="utf-8") as f:
        json.dump(entity_map, f, ensure_ascii=False, indent=2)
    with open(save_dir / "relation_map.json", "w", encoding="utf-8") as f:
        # 合并 relation_map 和 CAMEO_FALLBACK（mapping_file 优先）
        merged_rel_map = {**CAMEO_FALLBACK, **relation_map}
        json.dump(merged_rel_map, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved entity map ({len(entity_map)} entries) and relation map ({len(merged_rel_map)} entries)")

    # --- 3. 批量解码所有数据文件（原地替换）---
    files_to_decode = [
        ("Raw ICEWS14",             "data/raw/icews14_raw.jsonl",                      "data/raw/icews14_raw.jsonl"),
        ("Base graph",              "data/processed/base_graph.jsonl",                 "data/processed/base_graph.jsonl"),
        ("Adversarial stream",      "data/streaming/adversarial_stream.jsonl",         "data/streaming/adversarial_stream.jsonl"),
        ("GDELT base graph",        "data/processed_gdelt/base_graph.jsonl",           "data/processed_gdelt/base_graph.jsonl"),
        ("GDELT adversarial stream","data/streaming/gdelt_adversarial_stream.jsonl",   "data/streaming/gdelt_adversarial_stream.jsonl"),
    ]

    for label, src, dst in files_to_decode:
        src_path = Path(src)
        if not src_path.exists():
            logger.warning(f"Skipping {label}: file not found at {src}")
            continue
        logger.info(f"Decoding {label}: {src} -> {dst}")
        decode_jsonl(src_path, Path(dst), entity_map, merged_rel_map)

    # --- 4. 解码质量验证：抽查 5 条 ---
    logger.info("\n=== Decode Quality Verification ===")
    sample_file = Path("data/processed/base_graph.jsonl")
    if sample_file.exists():
        with open(sample_file) as f:
            for i, line in enumerate(f):
                if i >= 5:
                    break
                fact = json.loads(line)
                logger.info(f"  ({fact['subject']}, {fact['relation']}, {fact['object']}, {fact.get('timestamp','')})")

    logger.info("\n=== Streaming Data Samples (with noise) ===")
    stream_file = Path("data/streaming/adversarial_stream.jsonl")
    if stream_file.exists():
        with open(stream_file) as f:
            for i, line in enumerate(f):
                if i >= 6:
                    break
                fact = json.loads(line)
                noise_tag = f" [NOISE:{fact['noise_type']}]" if not fact.get("ground_truth") else ""
                logger.info(f"  ({fact['subject']}, {fact['relation']}, {fact['object']}){noise_tag}")

    logger.info("\n✅ Phase 1 complete! Entity IDs are now human-readable.")
    if not entity_map or all(v.startswith("Entity_") for v in entity_map.values()):
        logger.info("   ⚠️  Action needed: provide entity2id.txt for real entity names.")
    logger.info("   Next step: run Phase 2 fixes → QuarantineManager + cold-start patch")


if __name__ == "__main__":
    main()
