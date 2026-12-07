import json
from pathlib import PurePosixPath

from .incremental_export import IncrementalExport, entry_files, safe_path
from .store import Problem, now


class MultitaskIncremental(IncrementalExport):
    def config_files(self):
        names = ["classes.txt", "classes.json", "README.txt", "export_manifest.json"]
        subsets = ("train", "val", "test") if self.manifest["split_config"] else ("unassigned",)
        for task in self.manifest["task_types"]:
            if task in ("detect", "segment", "hand_pose"):
                names.extend(f"tasks/{task}/coco/{subset}.json" for subset in subsets)
            elif task == "ocr":
                names.extend(f"tasks/ocr/{kind}/{subset}.txt" for kind in ("det", "rec") for subset in subsets)
        return names

    def validate_entries(self):
        manifest = self.manifest
        if manifest.get("schema") != "labelpilot-multitask-export/2":
            raise Problem("旧多任务包不含逐文件完整性信息，请先完整导出到新目录", 422)
        ids, files, images = set(), set(), set()
        for entry in manifest["items"]:
            if self.checkpoint:
                self.checkpoint()
            identity, image = entry["id"], PurePosixPath(entry["image"])
            subset = entry["split"]
            suffix = f"/{subset}" if manifest["split_config"] else ""
            expected = {str(image), f"annotations{suffix}/{identity}.json"}
            if (identity in ids or str(image).casefold() in images or image.stem != identity
                    or image.parent.as_posix() != f"images{suffix}" or subset not in ("train", "val", "test", "unassigned")
                    or entry["annotation"] not in expected or not entry.get("files")
                    or set(entry["tasks"]) != set(manifest["task_types"])):
                raise Problem("多任务清单图片、任务或文件归属无效", 422)
            ids.add(identity)
            images.add(str(image).casefold())
            for task, output in entry["tasks"].items():
                for record in output.get("files", []):
                    name = record["path"]
                    member = PurePosixPath(name)
                    valid = (task == "segment" and member.parent.as_posix() == f"tasks/segment/masks{suffix}/{identity}"
                             or task == "semantic" and name == f"tasks/semantic/masks{suffix}/{identity}.png"
                             or task == "ocr" and member.parent.as_posix() == f"tasks/ocr/recognition{suffix}"
                             and member.stem.rsplit("_", 1)[0] == identity)
                    if not valid or member.suffix != ".png":
                        raise Problem("多任务清单包含不属于该图的任务文件", 422)
                    expected.add(name)
            if set(entry["files"]) != expected:
                raise Problem("多任务清单缺少配对文件或存在额外文件", 422)
            for name, stamp in entry["files"].items():
                safe_path(self.root, name)
                if name.casefold() in files or not isinstance(stamp.get("sha256"), str):
                    raise Problem("多任务清单包含重复文件或缺少指纹", 422)
                files.add(name.casefold())
                self.old_files.add(name)
            source = entry.get("source_id", identity)
            self.by_source.setdefault(source, []).append(entry)
            if "source_id" not in entry:
                self.originals[identity] = entry
        if any(source not in self.originals for source in self.by_source):
            raise Problem("多任务增强缺少对应原图", 422)
        originals = len(self.originals)
        if manifest["original_images"] != originals or manifest["augmented_images"] != len(ids) - originals:
            raise Problem("多任务清单数量不一致", 422)
        if manifest["split_config"] and any(manifest["split_counts"][subset] != sum(
                entry["split"] == subset for entry in manifest["items"]) for subset in ("train", "val", "test")):
            raise Problem("多任务清单划分数量不一致", 422)
        for name in self.config_files():
            expected = manifest.get("metadata_files", {}).get(name)
            if name != "export_manifest.json" and not expected:
                raise Problem(f"目标多任务包缺少配置指纹：{name}", 422)
            if not self.check_file(name, expected):
                raise Problem(f"目标多任务配置或汇总被修改，拒绝覆盖：{name}", 409)
            self.old_files.add(name)

    def merge(self, plan, dataset, manifest):
        retained = [entry for entry in self.manifest["items"] if entry.get("source_id", entry["id"]) not in self.changed]
        manifest["items"] = retained + manifest["items"]
        originals = [entry for entry in manifest["items"] if "source_id" not in entry]
        manifest.update(created_at=self.manifest["created_at"], updated_at=now(), incremental=self.summary(),
                        original_images=len(originals), augmented_images=len(manifest["items"]) - len(originals))
        if plan.split_config:
            manifest["split_counts"] = {subset: sum(entry["split"] == subset for entry in manifest["items"])
                                        for subset in ("train", "val", "test")}
            manifest["source_split_counts"] = {subset: sum(entry["split"] == subset for entry in originals)
                                               for subset in ("train", "val", "test")}
        manifest["integrity_check"].update(scope="new_and_updated_files; retained_files_checked_against_manifest",
                                           retained_images=len(retained))
        retained_images = {entry["image"] for entry in retained}
        retained_crops = {name for entry in retained for name in entry_files(entry, manifest)
                          if name.startswith("tasks/ocr/recognition/")}
        for name in self.config_files():
            if "/coco/" in name:
                old = json.loads(safe_path(self.root, name).read_bytes())
                new = json.loads(dataset.read(name))
                combined = {"images": [], "annotations": [], "categories": new["categories"]}
                for records, selected in ((old, retained_images), (new, None)):
                    identities = {}
                    for image in records["images"]:
                        if selected is not None and image["file_name"] not in selected:
                            continue
                        identity = len(combined["images"]) + 1
                        identities[image["id"]] = identity
                        combined["images"].append({**image, "id": identity})
                    for annotation in records["annotations"]:
                        if annotation["image_id"] in identities:
                            combined["annotations"].append({**annotation, "id": len(combined["annotations"]) + 1,
                                                            "image_id": identities[annotation["image_id"]]})
                dataset.rewrite(name, json.dumps(combined, ensure_ascii=False, allow_nan=False))
            elif name.startswith(("tasks/ocr/det/", "tasks/ocr/rec/")):
                allowed = retained_images if "/det/" in name else retained_crops
                lines = [line for line in safe_path(self.root, name).read_text(encoding="utf8").splitlines()
                         if line.split("\t", 1)[0] in allowed]
                lines.extend(dataset.read(name).decode("utf8").splitlines())
                dataset.rewrite(name, "".join(line + "\n" for line in lines))
        dataset.rewrite("export_manifest.json", json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2))
        return manifest
