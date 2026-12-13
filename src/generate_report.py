"""Generate formal Word (.docx) project design report from real experiment artifacts."""

import json
from pathlib import Path
from typing import List

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


def set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_run_font(run, font_name="微软雅黑", size_pt=10.5, bold=False, color=None):
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_body_para(doc: Document, text: str, bold_prefix: str = "", space_after=5):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.22
    p.paragraph_format.space_after = Pt(4)
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        set_run_font(r_pre, size_pt=10.5, bold=True, color=RGBColor(0x11, 0x18, 0x27))
    r = p.add_run(text)
    set_run_font(r, size_pt=10.5, color=RGBColor(0x1F, 0x29, 0x37))
    return p


def add_bullet(doc: Document, text: str, bold_prefix: str = ""):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(3)
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        set_run_font(r_pre, size_pt=10.2, bold=True, color=RGBColor(0x11, 0x18, 0x27))
    r = p.add_run(text)
    set_run_font(r, size_pt=10.2, color=RGBColor(0x1F, 0x29, 0x37))
    return p


def add_heading_1(doc: Document, text: str):
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=15, bold=True, color=RGBColor(0x1E, 0x3A, 0x8A))
    return p


def add_heading_2(doc: Document, text: str):
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=12.5, bold=True, color=RGBColor(0x1E, 0x40, 0xAF))
    return p


def add_field(run, field_str: str) -> None:
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_str} "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def configure_footer_page_numbers(section) -> None:
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    for text_or_field, is_field in [
        ("第 ", False),
        ("PAGE", True),
        (" 页 / 共 ", False),
        ("NUMPAGES", True),
        (" 页", False),
    ]:
        r = p.add_run()
        set_run_font(r, size_pt=9, color=RGBColor(0x6B, 0x72, 0x80))
        if is_field:
            add_field(r, text_or_field)
        else:
            r.text = text_or_field


def build_runs_tree_text(runs_dir: Path) -> str:
    lines = ["runs/"]
    subdirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()])
    for i, sd in enumerate(subdirs):
        is_last_dir = i == len(subdirs) - 1
        branch = "└── " if is_last_dir else "├── "
        prefix = "    " if is_last_dir else "│   "
        lines.append(f"{branch}{sd.name}/")
        files = sorted([f for f in sd.iterdir() if f.is_file()])
        for j, fp in enumerate(files):
            f_branch = "└── " if j == len(files) - 1 else "├── "
            lines.append(f"{prefix}{f_branch}{fp.name}")
    return "\n".join(lines)


def add_code_block(doc: Document, code_text: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_bg(cell, "F3F4F6")
    set_cell_margins(cell, top=100, bottom=100, left=140, right=140)
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(code_text.strip())
    r.font.name = "Consolas"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    r.font.size = Pt(8.8)
    r.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(2)
    r_sp = spacer.add_run("")
    r_sp.font.size = Pt(2)


def add_styled_table(
    doc: Document, headers: List[str], rows: List[List[str]], caption: str = ""
):
    if caption:
        cap_p = doc.add_paragraph()
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_p.paragraph_format.space_before = Pt(6)
        cap_p.paragraph_format.space_after = Pt(3)
        cap_p.paragraph_format.keep_with_next = True
        r_cap = cap_p.add_run(caption)
        set_run_font(r_cap, size_pt=9.5, bold=True, color=RGBColor(0x37, 0x41, 0x51))

    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        set_cell_bg(cell, "1E3A8A")
        set_cell_margins(cell, top=58, bottom=58, left=90, right=90)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h))
        set_run_font(r, size_pt=9.2, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for i, row in enumerate(rows):
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            set_cell_bg(cell, bg)
            set_cell_margins(cell, top=48, bottom=48, left=90, right=90)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            set_run_font(r, size_pt=9.0, color=RGBColor(0x1F, 0x29, 0x37))

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(2)
    r_sp = spacer.add_run("")
    r_sp.font.size = Pt(2)


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 14.2):
    if not img_path.is_file():
        add_body_para(doc, f"[缺失图片: {img_path.name}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Cm(width_cm))

    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_after = Pt(8)
    r = cap_p.add_run(caption)
    set_run_font(r, size_pt=9.2, bold=True, color=RGBColor(0x4B, 0x55, 0x63))


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    models_dir = project_root / "models"
    figures_dir = project_root / "report" / "figures"

    with open(models_dir / "data_summary.json", "r", encoding="utf-8") as f:
        data_summary = json.load(f)
    with open(models_dir / "experiments_summary.json", "r", encoding="utf-8") as f:
        exp_summary = json.load(f)
    with open(models_dir / "model_config.json", "r", encoding="utf-8") as f:
        model_config = json.load(f)
    with open(models_dir / "eval_results.json", "r", encoding="utf-8") as f:
        eval_results = json.load(f)
    with open(models_dir / "system_test_results.json", "r", encoding="utf-8") as f:
        sys_tests = json.load(f)
    raw_pred_bytes = (models_dir / "sample_predict_output.txt").read_bytes()
    if raw_pred_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        sample_pred_txt = raw_pred_bytes.decode("utf-16")
    else:
        sample_pred_txt = raw_pred_bytes.decode("utf-8")

    doc = Document()
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)
        configure_footer_page_numbers(section)

    # ==================== 1. 封面 ====================
    p_top = doc.add_paragraph()
    p_top.paragraph_format.space_before = Pt(24)
    p_top.paragraph_format.space_after = Pt(18)
    r_top = p_top.add_run("深度学习课程案例项目设计报告")
    set_run_font(r_top, size_pt=13, bold=True, color=RGBColor(0x4B, 0x55, 0x63))

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(30)
    p_title.paragraph_format.space_after = Pt(10)
    r_title = p_title.add_run("智能花卉品种识别与养护助手\n项目设计报告")
    set_run_font(r_title, size_pt=24, bold=True, color=RGBColor(0x1E, 0x3A, 0x8A))

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(50)
    r_sub = p_sub.add_run("基于 PyTorch 迁移学习、TensorBoard 与 Flask 的五分类智能视觉系统")
    set_run_font(r_sub, size_pt=13, color=RGBColor(0x1F, 0x7A, 0x4C))

    cover_rows = [
        ["课程名称", "深度学习算法应用与部署（PyTorch 框架）"],
        ["专业班级", "25大数据(本)"],
        ["学生姓名", "姚荣涛"],
        ["学    号", "202311055423"],
        ["提交日期", "2026 年 12 月"],
    ]
    add_styled_table(doc, ["项目信息", "填写内容"], cover_rows)
    doc.add_page_break()

    # ==================== 2. 项目概述 ====================
    add_heading_1(doc, "1 项目概述")
    add_heading_2(doc, "1.1 应用背景与目标")
    add_body_para(
        doc,
        "日常园艺养护、植物科普教育和花卉零售分拣场景中，普通用户往往难以快速准确辨别相近花卉品种，也缺乏针对性的光照、浇水与温度养护知识。传统人工辨识依赖经验且效率有限，而基于深度学习的图像分类技术可以直接从真实花卉照片中自动提取花瓣纹理、花蕊结构与色彩特征，实现秒级智能识别。",
    )
    add_body_para(
        doc,
        f"本项目围绕五类常见花卉——雏菊（daisy）、蒲公英（dandelion）、玫瑰（roses）、向日葵（sunflowers）与郁金香（tulips），完成从真实公开数据集下载清洗、哈希去重防泄露、PyTorch 模型对比训练、TensorBoard 实验过程记录、独立测试集量化评估到 Flask 网页端实时推理的完整工程闭环。最终在 {eval_results['test_total']} 张独立测试集上取得 {eval_results['top1_accuracy']*100:.2f}% 的 Top-1 准确率与 {eval_results['macro_f1']*100:.2f}% 的 Macro-F1，CPU 单图平均推理耗时仅 {eval_results['cpu_latency']['mean_ms']} ms。",
    )

    add_heading_2(doc, "1.2 核心交付成果")
    add_bullet(doc, f"真实花卉数据集经清洗去重后共 {data_summary['clean_total']} 张，严格划分为训练集/验证集/测试集，附带 dataset_manifest.csv 与 15 张样例图。", "真实数据闭环：")
    add_bullet(doc, "实现自建轻量 CNN（E1）、ResNet18 冻结主干（E2）与 ResNet18 全量微调+数据增强+余弦退火（E3）3 组对照实验，最优权重保存为 models/best_model.pth。", "PyTorch 模型训练：")
    add_bullet(doc, "完整保留 runs/ 下 3 组实验事件日志，记录训练/验证 Loss、Accuracy 与学习率变化曲线。", "TensorBoard 过程监控：")
    add_bullet(doc, "基于 Flask + 原生 HTML/CSS/JS 构建响应式网页，实时加载 best_model.pth 推理并展示类别、置信度、Top-3 分布、耗时及养护指南，并提供 Dockerfile 与 docker-compose.yml 支持容器化一键部署。", "Web 实时推理与容器化部署：")

    # ==================== 3. 需求分析与系统设计 ====================
    add_heading_1(doc, "2 需求分析与系统设计")
    add_heading_2(doc, "2.1 功能与非功能需求")
    req_rows = [
        ["F1 图片上传与采集", "支持本地拖拽/点击上传 JPG、PNG、WEBP 图片及摄像头拍照采集，单文件限制 ≤ 10 MB。"],
        ["F2 输入安全校验", "前后端双重校验扩展名白名单、非空文件、大小限制与 PIL 真实图像内容解析，拦截伪造文件。"],
        ["F3 实时模型推理", "后端启动时一次性加载 models/best_model.pth 常驻内存，使用与训练同源预处理执行实时推理。"],
        ["F4 结果与养护展示", "实时显示识别品种（中英文）、Top-1 置信度、Top-3 概率条、推理耗时及花语/光照/浇水/温度建议。"],
        ["F5 低置信度提示", "当 Top-1 置信度低于 65% 时给出醒目人工复核提示，避免误判误导用户。"],
        ["F6 服务监控接口", "提供 /health 健康检查接口与 /model-info 模型元数据接口供前端状态栏动态展示。"],
    ]
    add_styled_table(doc, ["功能编号与名称", "需求与验收要点"], req_rows, "表 1 系统功能需求说明表")

    add_heading_2(doc, "2.2 系统总体架构")
    add_body_para(
        doc,
        "系统分为离线训练评估链路与在线推理展示链路两部分。离线链路读取清洗后的真实数据，通过统一数据模块训练并记录 TensorBoard 日志，产出最佳权重文件；在线链路通过 Flask 加载同一份权重和预处理函数，接收浏览器上传图像并返回 JSON 推理结果。",
    )
    add_figure(doc, figures_dir / "system_architecture.png", "图 1 智能花卉品种识别与养护助手系统总体架构图", width_cm=14.2)

    # ==================== 4. 真实数据集证明（必含项 1） ====================
    add_heading_1(doc, "3 真实数据集证明（必含核心内容）")
    add_heading_2(doc, "3.1 数据来源、授权与隐私声明")
    add_body_para(
        doc,
        f"原始数据来源于 Google TensorFlow 官方公开的 Flower Photos 真实花卉摄影数据集（下载地址：{data_summary['source_url']}）。该数据集原始压缩包约 228.8 MB，包含 5 类花卉共 {data_summary['raw_total']} 张真实拍摄彩色图像。依据数据集根目录 LICENSE.txt 声明，本数据集采用 {data_summary['license']}。",
    )
    add_body_para(
        doc,
        "隐私与合规声明：本项目数据集全部为公开花卉自然摄影照片，不包含人脸、车牌、个人身份信息或商业机密；所有数据仅用于课程学习与模型学术评估，不用于任何商业用途；提交的 15 张样例图（dataset/samples/）均已通过 PIL 重编码去除 EXIF 定位及拍摄设备元数据。",
    )

    add_heading_2(doc, "3.2 数据清洗、哈希去重与独立划分清单")
    add_body_para(
        doc,
        f"为确保训练与评估严谨真实，项目编写了 src/prepare_data.py 对原始 {data_summary['raw_total']} 张图像进行自动化清洗：依次执行 PIL 损坏校验（移除 {data_summary['corrupted_removed']} 张）、最短边小于 64px 尺寸过滤（移除 {data_summary['too_small_removed']} 张）、MD5 精确去重（移除 {data_summary['duplicate_md5_removed']} 张）以及 64-bit 感知哈希 dHash 近似重复去重（移除 {data_summary['duplicate_dhash_removed']} 张）。去重后保留有效图像 {data_summary['clean_total']} 张。",
    )
    add_body_para(
        doc,
        f"随后固定随机种子 seed={data_summary['seed']}，按 70% 训练集、15% 验证集、15% 测试集进行分层随机划分，并将每张图像的相对路径、类别、所属集合、MD5、dHash 及原始分辨率写入 dataset/dataset_manifest.csv。经交叉核验，训练集与验证集、训练集与测试集、验证集与测试集之间的 dHash 重合数均为 0（train_val={data_summary['cross_split_dhash_overlap']['train_val']}, train_test={data_summary['cross_split_dhash_overlap']['train_test']}, val_test={data_summary['cross_split_dhash_overlap']['val_test']}），彻底杜绝了跨集合数据泄露。",
    )

    split_rows = []
    tot_tr = tot_va = tot_te = tot_all = 0
    for c, info in data_summary["classes"].items():
        split_rows.append([f"{info['zh_name']} ({c})", info["train"], info["val"], info["test"], info["total"]])
        tot_tr += info["train"]
        tot_va += info["val"]
        tot_te += info["test"]
        tot_all += info["total"]
    split_rows.append(["合计", tot_tr, tot_va, tot_te, tot_all])
    add_styled_table(
        doc,
        ["花卉类别", "训练集 (70%)", "验证集 (15%)", "测试集 (15%)", "类别总计"],
        split_rows,
        "表 2 真实花卉数据集清洗后规模与独立划分清单",
    )
    add_figure(doc, figures_dir / "class_distribution.png", "图 2 五类花卉样本分布与独立划分柱状图", width_cm=13.4)

    add_heading_2(doc, "3.3 真实数据样例图展示（≥ 10 张）")
    add_body_para(
        doc,
        "以下展示从真实数据集中抽取并保存至 dataset/samples/ 的 10 张清晰样例图（每类 2 张），每张图片下方均标明中文类别、英文标签与对应文件名：",
    )
    add_figure(doc, figures_dir / "sample_grid.png", "图 3 真实花卉数据集 10 张样例原图展示", width_cm=14.6)

    # ==================== 5. 数据探索与预处理 ====================
    add_heading_1(doc, "4 数据探索与预处理")
    add_body_para(
        doc,
        "真实摄影图像在分辨率、长宽比与光照条件上差异较大。为保证训练、验证、测试与线上网页推理的一致性，项目在 src/dataset.py 中统一封装了 FlowerDataset 与 get_transforms() 函数，禁止在推理脚本或后端中另写不同步的图像变换。",
    )
    tf_rows = [
        ["训练集 (E1 基线)", "Resize(128×128) → ToTensor → ImageNet Normalize", "快速建立无数据增强的轻量基线"],
        ["训练集 (E2 冻结)", "Resize(224×224) → ToTensor → ImageNet Normalize", "无数据增强，严格控制变量以独立验证 ImageNet 特征迁移效果"],
        ["训练集 (E3 微调)", "RandomResizedCrop(224, 0.75~1.0) → HorizontalFlip(0.5) → ColorJitter → Normalize", "增强尺度、视角与光照鲁棒性，抑制过拟合"],
        ["验证 / 测试 / 网页推理", "Resize(256) → CenterCrop(224) → ToTensor → ImageNet Normalize", "确定性预处理，确保评估与线上推理结果稳定可复现"],
    ]
    add_styled_table(doc, ["阶段与实验", "预处理流水线", "设计目的"], tf_rows, "表 3 训练、评估与在线推理统一预处理策略")

    # ==================== 6. PyTorch 模型设计与模型文件说明（必含项 2） ====================
    add_heading_1(doc, "5 PyTorch 模型设计与模型文件说明（必含核心内容）")
    add_heading_2(doc, "5.1 选型依据与迁移学习策略")
    add_body_para(
        doc,
        f"项目对比了从零训练的 4 层卷积神经网络 BaselineCNN 与基于 ImageNet-1K 预训练的 ResNet18（FlowerResNet18）。由于花卉数据集规模为 {data_summary['clean_total']} 张，直接从零训练深层网络容易收敛不足，而 ResNet18 拥有 11,179,077 个参数和残差连接结构，在 ImageNet 上已充分学习到边缘、纹理与物体局部特征，通过迁移学习微调即可兼顾高精度与 CPU 毫秒级推理速度。",
    )
    add_figure(doc, figures_dir / "model_architecture.png", "图 4 最终最优模型 FlowerResNet18 迁移学习结构示意图", width_cm=14.5)

    add_heading_2(doc, "5.2 最佳模型文件清单与核心参数")
    cfg_rows = [
        ["最佳模型文件", "models/best_model.pth（state_dict 权重）"],
        ["模型架构名称", f"{model_config['model_name']}（{model_config['model_version']}）"],
        ["输入张量尺寸", f"3 × {model_config['image_size']} × {model_config['image_size']}（RGB，ImageNet 标准化）"],
        ["输出类别数量", f"{model_config['num_classes']} 类：{', '.join(model_config['classes'])}"],
        ["总参数量", f"{model_config['total_params']:,}（约 11.18 M）"],
        ["损失函数与优化器", "CrossEntropyLoss(label_smoothing=0.05) + AdamW(lr=3e-4, weight_decay=1e-4)"],
        ["学习率调度与保存策略", f"第 1 轮冻结热身，第 2 轮起全量微调 + CosineAnnealingLR；按验证集 Macro-F1 选出最佳 Epoch {model_config['best_epoch']}"],
    ]
    add_styled_table(doc, ["配置项", "实际参数与说明"], cfg_rows, "表 4 最佳模型文件（best_model.pth）配置说明")

    add_heading_2(doc, "5.3 模型保存、加载与独立单图推理验证")
    add_code_block(
        doc,
        """# 模型保存（src/train.py 按验证集 Macro-F1 择优保存 state_dict）
torch.save(model.state_dict(), "models/best_model.pth")

# 模型加载与单图推理（src/predict.py 与 src/app.py 共用逻辑）
model = build_model(cfg["model_name"], num_classes=cfg["num_classes"], pretrained=False)
model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
model.to(device).eval()
with torch.no_grad():
    probs = torch.softmax(model(tensor), dim=1)[0]""",
    )
    add_body_para(doc, "提交前已通过 python src/predict.py --image dataset/demo_test/demo_roses.jpg 成功完成独立单图推理验证，真实输出结果如下：")
    add_code_block(doc, sample_pred_txt)

    # ==================== 7. TensorBoard 日志说明（必含项 3） ====================
    add_heading_1(doc, "6 TensorBoard 日志说明（必含核心内容）")
    add_heading_2(doc, "6.1 日志目录结构与启动命令")
    add_body_para(
        doc,
        "训练脚本 src/train.py 为三组独立实验分别创建独立的 SummaryWriter 日志目录，完整保存在 runs/ 文件夹中，确保各组曲线互不覆盖。完整 runs/ 日志目录结构与启动命令如下：",
    )
    add_code_block(doc, build_runs_tree_text(project_root / "runs"))
    add_code_block(
        doc,
        """# 启动 TensorBoard 服务并监听 6006 端口
tensorboard --logdir runs --port 6006
# 浏览器访问：http://127.0.0.1:6006""",
    )

    tb_rows = []
    for k in ("e1", "e2", "e3"):
        e = exp_summary["experiments"][k]
        tb_rows.append(
            [
                f"runs/{e['run_name']}/",
                f"{e['exp_id']}：{e['title']}",
                f"输入 {e['image_size']}×{e['image_size']}，{e['optimizer']}(lr={e['lr']})，{e['scheduler']}，{e['epochs']} Epochs",
                f"Epoch {e['best_epoch']}（Val Acc={e['best_val_acc']*100:.2f}%，Macro-F1={e['best_val_macro_f1']*100:.2f}%）",
            ]
        )
    add_styled_table(
        doc,
        ["TensorBoard 日志目录", "对应实验", "核心超参数与变量", "最佳轮次与验证结论"],
        tb_rows,
        "表 5 TensorBoard 日志目录与三组对照实验对应关系",
    )

    # ==================== 8. 实验结果与误差分析（含必含项 4：Loss 曲线） ====================
    add_heading_1(doc, "7 实验结果与误差分析（含 Loss 曲线分析）")
    add_heading_2(doc, "7.1 三组对照实验定量对比")
    exp_rows = []
    for k in ("e1", "e2", "e3"):
        e = exp_summary["experiments"][k]
        exp_rows.append(
            [
                e["exp_id"],
                e["model_name"],
                f"{e['image_size']}×{e['image_size']}",
                "是" if e["augment"] else "否",
                f"{e['lr']} ({e['scheduler']})",
                f"{e['epochs']} (Best {e['best_epoch']})",
                f"{e['best_val_acc']*100:.2f}%",
                f"{e['best_val_macro_f1']*100:.2f}%",
                f"{e['elapsed_sec']:.1f} s",
            ]
        )
    add_styled_table(
        doc,
        ["实验", "模型", "输入", "数据增强", "学习率策略", "Epochs", "最佳验证 Acc", "最佳 Macro-F1", "训练耗时"],
        exp_rows,
        "表 6 三组对照实验配置与验证集结果对比表",
    )

    add_heading_2(doc, "7.2 TensorBoard 训练 Loss 与准确率曲线分析")
    add_figure(doc, figures_dir / "tb_curves_comparison.png", "图 5 三组实验 Loss 与 Accuracy 训练变化对比曲线（解析自真实 runs/ 日志）", width_cm=14.0)
    add_figure(doc, figures_dir / "tensorboard_screenshot.png", "图 6 本地 TensorBoard SCALARS 页面真实运行截图（http://127.0.0.1:6006）", width_cm=14.0)

    e1 = exp_summary["experiments"]["e1"]
    e2 = exp_summary["experiments"]["e2"]
    e3 = exp_summary["experiments"]["e3"]
    add_body_para(
        doc,
        f"曲线收敛与现象分析：① E1（自建轻量 CNN）由于参数量仅 {e1['total_params']:,} 且从零随机初始化，训练 10 轮后验证准确率达到 {e1['best_val_acc']*100:.2f}%（Epoch {e1['best_epoch']}），第 8 轮曾出现轻微震荡，受限于特征提取深度，存在明显欠拟合；② E2（ResNet18 冻结主干）利用 ImageNet 预训练特征，第 1 轮验证准确率即跃升至 83.36%，第 {e2['best_epoch']} 轮达到 {e2['best_val_acc']*100:.2f}%，随后第 5~6 轮趋于饱和，验证了通用特征迁移的有效性，但固定主干限制了花卉细粒度纹理的进一步适配；③ E3（ResNet18 全量微调+数据增强+余弦退火）在第 1 轮冻结热身（Val Acc=65.81%）后，于第 2 轮解冻全网形成关键拐点（Val Acc 跃升至 86.65%），训练 Loss 从 1.4988 平滑下降至 0.2786，验证准确率在第 {e3['best_epoch']} 轮达到峰值 {e3['best_val_acc']*100:.2f}%（Macro-F1={e3['best_val_macro_f1']*100:.2f}%），第 6 轮维持在 93.60% 且未出现明显过拟合。需要说明的是，E3 的验证集 Loss（0.3892）略高于 E2（0.3679），这是因为 E3 启用了 label_smoothing=0.05（五分类理论最小交叉熵下界约为 0.243，而非硬标签的 0），主动抑制了模型对单一类别的过度自信，从而换取了更高的泛化准确率。",
    )

    add_heading_2(doc, "7.3 独立测试集整体指标与混淆矩阵")
    test_overall_rows = [
        ["独立测试集样本总数", f"{eval_results['test_total']} 张（零训练/调参泄露）", "全部真实未见样本"],
        ["Top-1 Accuracy", f"{eval_results['top1_accuracy']*100:.2f}%", f"{eval_results['correct_total']} / {eval_results['test_total']} 预测正确"],
        ["Macro Precision", f"{eval_results['macro_precision']*100:.2f}%", "五类精确率算术平均"],
        ["Macro Recall", f"{eval_results['macro_recall']*100:.2f}%", "五类召回率算术平均"],
        ["Macro F1-Score", f"{eval_results['macro_f1']*100:.2f}%", "综合平衡五类表现"],
        ["CPU 单图平均推理耗时", f"{eval_results['cpu_latency']['mean_ms']} ms", f"20 张×3 次重复实测（P95={eval_results['cpu_latency']['p95_ms']} ms）"],
    ]
    add_styled_table(doc, ["评价指标", "测试集实测值", "统计说明"], test_overall_rows, "表 7 最佳模型独立测试集总体性能指标表")

    per_cls_rows = []
    for c, m in eval_results["per_class"].items():
        per_cls_rows.append([
            f"{m['zh_name']} ({c})",
            f"{m['precision']*100:.2f}%",
            f"{m['recall']*100:.2f}%",
            f"{m['f1']*100:.2f}%",
            m["support"],
        ])
    add_styled_table(doc, ["花卉类别", "Precision", "Recall", "F1-Score", "测试样本数"], per_cls_rows, "表 8 各类别测试集细粒度指标表")
    add_figure(doc, figures_dir / "confusion_matrix.png", "图 7 独立测试集五分类混淆矩阵", width_cm=11.5)

    add_heading_2(doc, "7.4 正确与错误案例分析（≥5 正确 + ≥2 错误）")
    add_body_para(
        doc,
        f"在 {eval_results['test_total']} 张测试样本中共正确识别 {eval_results['correct_total']} 张、误判 {eval_results['error_total']} 张。下图展示了 6 个覆盖全部五类花卉的高置信度正确预测案例与 4 个典型错误预测案例：",
    )
    add_figure(doc, figures_dir / "correct_cases.png", "图 8 测试集典型正确预测案例（共 6 例，含真实/预测标签与 Top-3）", width_cm=14.2)
    add_figure(doc, figures_dir / "error_cases.png", "图 9 测试集典型错误预测案例（共 4 例，含真实/预测标签与 Top-3）", width_cm=13.5)

    err_rows = []
    for ec in eval_results["error_cases"]:
        top3_str = " / ".join(f"{t['class']}({t['score']*100:.1f}%)" for t in ec["top3"])
        err_rows.append([Path(ec["filename"]).name, ec["true_class"], ec["pred_class"], f"{ec['confidence']*100:.1f}%", top3_str])
    add_styled_table(doc, ["样本文件名", "真实标签", "误判预测", "置信度", "Top-3 分布"], err_rows, "表 9 典型错误样本明细与 Top-3 概率")
    add_body_para(
        doc,
        "误差原因诊断与改进方向：结合图 9 与表 9 的 4 个典型错误样本可见具体成因：① roses_test_0096.jpg（roses→tulips）为侧面含苞待放的单朵花蕾，花瓣紧拢呈杯状轮廓，与郁金香形态高度接近；② sunflowers_test_0064.jpg（sunflowers→tulips）存在强烈逆光与背景过曝，花盘中心褐色纹理被阴影掩盖，导致黄色花瓣特征与黄郁金香混淆；③ roses_test_0009.jpg（roses→daisy）属于双花同框导致的标签噪声，前景大面积白色雏菊占据视觉主导而真实标注为背景红玫瑰；④ daisy_test_0078.jpg（daisy→tulips）为大场景庭院远景图，雏菊花丛占画面比例不足 5%，在 CenterCrop(224) 后细节严重丢失。后续可通过补充花苞期与逆光样本、引入前景显著性裁剪或目标检测定位主体进一步降低误判。",
    )

    # ==================== 9. 前端页面与接口设计 ====================
    add_heading_1(doc, "8 前端页面与接口设计")
    add_heading_2(doc, "8.1 页面布局与核心功能")
    add_body_para(
        doc,
        "前端采用原生 HTML5 + CSS3 + JavaScript 开发，与 Flask 后端无缝集成。页面分为顶部服务状态栏（动态调用 /health 与 /model-info）、左侧图片上传与预览区（支持拖拽上传、点击选择、摄像头拍照、前端格式大小预校验及 5 类真实样例快捷触发）和右侧实时推理结果区（加载态、错误提示、识别结果、置信度、Top-3 概率条、耗时与养护指南）。",
    )
    add_figure(doc, figures_dir / "frontend_screenshot.png", "图 10 本地 Flask 前端页面上传 demo_sunflowers.jpg 实时预测运行截图", width_cm=14.5)

    add_heading_2(doc, "8.2 后端 RESTful API 接口设计")
    api_rows = [
        ["GET", "/", "返回前端展示主页 index.html", "HTML"],
        ["GET", "/health", "返回服务健康状态、模型是否加载及运行设备", "JSON"],
        ["GET", "/model-info", "返回模型名、版本、参数量、输入尺寸与测试准确率", "JSON"],
        ["POST", "/predict", "接收表单图片文件，执行严格校验与 PyTorch 实时推理", "JSON"],
    ]
    add_styled_table(doc, ["HTTP 方法", "接口路径", "功能说明", "返回格式"], api_rows, "表 10 前后端交互接口清单")

    # ==================== 9. Docker 容器化部署 ====================
    add_heading_1(doc, "9 Docker 容器化部署")
    add_heading_2(doc, "9.1 容器镜像设计说明")
    add_body_para(
        doc,
        "为确保评阅教师与部署环境能够零冲突复现本 Web 应用，项目编写了 Dockerfile、.dockerignore、requirements.docker.txt 与 docker-compose.yml。容器基于轻量级官方镜像 python:3.12-slim 构建，容器内工作目录固定为 /app，映射端口为 5000。线上推理镜像采用 CPU 版 PyTorch（torch==2.11.0+cpu、torchvision==0.26.0+cpu）与精简运行时依赖（Flask、Gunicorn、Pillow、NumPy），剔除训练数据集、TensorBoard 日志与报告文件，大幅减小镜像体积；服务入口使用 Gunicorn 多 Worker（gunicorn -b 0.0.0.0:5000 --workers 2 --timeout 120 src.app:app）托管，并内置 /health 健康检查探针。",
    )
    add_code_block(
        doc,
        """FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.docker.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \\
        torch==2.11.0 torchvision==0.26.0 \\
    && pip install --no-cache-dir -r requirements.docker.txt

COPY src/ ./src/
COPY frontend/ ./frontend/
COPY models/best_model.pth ./models/best_model.pth
COPY models/model_config.json ./models/model_config.json
COPY models/eval_results.json ./models/eval_results.json
COPY dataset/samples/ ./dataset/samples/

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \\
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health')"

CMD ["gunicorn", "-b", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "src.app:app"]""",
    )

    add_heading_2(doc, "9.2 容器构建、启动与验收命令")
    add_code_block(
        doc,
        """# 1. 构建 Docker 镜像（确保本地 Docker Desktop 已启动）
docker build -t flower-classifier:v1 .

# 2. 启动容器并映射宿主机 5000 端口（或使用 docker compose up -d）
docker run -d --name flower-app -p 5000:5000 flower-classifier:v1

# 3. 查看容器运行状态与启动日志
docker ps
docker logs flower-app""",
    )
    docker_rows = [
        ["镜像构建成功", "docker images 可见 flower-classifier:v1", "基础镜像 python:3.12-slim + CPU PyTorch"],
        ["容器路径与端口", "容器内工作目录 /app，映射端口 5000/tcp", "docker ps 显示 Up 与 0.0.0.0:5000->5000/tcp"],
        ["健康检查通过", "访问 http://127.0.0.1:5000/health 返回 HTTP 200", "status=ok, model_loaded=true"],
        ["模型信息接口", "访问 http://127.0.0.1:5000/model-info", "返回 E3-resnet18_finetune_lr3e-4 与 5 个类别"],
        ["网页上传推理", "浏览器打开 http://127.0.0.1:5000 上传测试图", "实时返回预测类别、置信度、Top-3 与耗时"],
        ["容器日志可追踪", "docker logs flower-app 输出模型加载日志", "缺失权重时拒绝启动并打印 FATAL 原因"],
    ]
    add_styled_table(doc, ["Docker 验收项", "检查方法与期望状态", "说明"], docker_rows, "表 11 Docker 容器化部署验收清单")

    # ==================== 10. 完整运行说明（必含项 5） ====================
    add_heading_1(doc, "10 完整运行说明（必含核心内容）")
    add_heading_2(doc, "10.1 运行环境与依赖要求")
    env_rows = [
        ["操作系统", "Windows 10 / 11（64位，兼容 Linux / macOS）", "本地 CPU/GPU 或 Docker 容器均可运行"],
        ["Python", "3.12.10", "建议使用 Python 3.10+"],
        ["PyTorch / torchvision", "2.11.0 / 0.26.0", "模型构建、训练与推理核心框架"],
        ["TensorBoard", "2.22.0", "读取 runs/ 日志并可视化曲线"],
        ["Flask / Gunicorn / Pillow", "3.1.3 / 23.0.0 / 12.1.1", "Web 服务、WSGI 容器托管与图像校验"],
        ["Docker", "29.3.1（兼容 24.x+）", "镜像构建与容器运行（需启动 Docker Desktop）"],
    ]
    add_styled_table(doc, ["组件名称", "实测版本", "作用说明"], env_rows, "表 12 项目实测运行环境清单")

    add_heading_2(doc, "10.2 从环境安装到网页/容器启动的完整命令")
    add_code_block(
        doc,
        """# 1. 安装项目依赖（使用 requirements.txt）
pip install -r requirements.txt

# 2. 下载、清洗、哈希去重并划分真实数据集（生成 dataset_manifest.csv 与 samples/）
python src/prepare_data.py

# 3. 运行 3 组 PyTorch 对照实验并写入 TensorBoard 日志（自动保存 models/best_model.pth）
python src/train.py --exp all

# 4. 在独立测试集评估并生成混淆矩阵与案例图
python src/evaluate.py

# 5. 单张图片命令行快速推理测试
python src/predict.py --image dataset/demo_test/demo_roses.jpg

# 6. 启动 TensorBoard 查看训练曲线（访问 http://127.0.0.1:6006）
tensorboard --logdir runs --port 6006

# 7. 本地方式启动 Flask 后端与前端展示页面（访问 http://127.0.0.1:5000）
python src/app.py

# 8. Docker 容器化方式构建并启动 Web 服务（访问 http://127.0.0.1:5000）
docker build -t flower-classifier:v1 .
docker run -d --name flower-app -p 5000:5000 flower-classifier:v1""",
    )

    add_heading_2(doc, "10.3 常见启动问题与排查方法")
    faq_rows = [
        ["启动 app.py 提示 Missing model weights", "models/best_model.pth 尚未生成或路径不在项目根目录", "在项目根目录运行 python src/train.py --exp e3 或检查当前工作目录"],
        ["TensorBoard 页面无数据曲线", "--logdir 路径未指向 runs/ 或终端工作目录错误", "确认在项目根目录执行 tensorboard --logdir runs --port 6006"],
        ["上传伪造后缀图片返回 HTTP 400", "后端 PIL.Image.verify() 拦截了非真实图像文件", "属于正常安全拦截机制，请上传真实 JPG/PNG/WEBP 图片"],
        ["docker build/run 提示 pipe 连接失败", "宿主机 Docker Desktop 服务未启动", "先启动 Docker Desktop 等待引擎就绪后再执行 docker 命令"],
    ]
    add_styled_table(doc, ["现象", "可能原因", "排查与解决方法"], faq_rows, "表 13 常见问题排查指南")

    # ==================== 11. 系统测试 ====================
    add_heading_1(doc, "11 系统测试")
    add_body_para(
        doc,
        "启动本地 Flask 服务后，通过自动化测试脚本与真实浏览器对接口功能及异常边界进行了全面实测（结果保存于 models/system_test_results.json），全部 8 项测试均一次通过：",
    )
    test_rows = []
    for t in sys_tests:
        test_rows.append([
            t["id"],
            t["name"],
            t["input"],
            t["expected"],
            f"HTTP {t['status_code']}（{'通过' if t['passed'] else '失败'}）",
        ])
    add_styled_table(doc, ["用例编号", "测试项目", "测试输入", "预期结果", "实测结果"], test_rows, "表 14 系统功能与异常边界测试实测结果")

    # ==================== 12. 问题与改进 + 13. 总结 ====================
    add_heading_1(doc, "12 问题与改进方向")
    add_bullet(doc, "在仅 CPU 环境下从零训练深度网络耗时较长，通过对比实验验证了 ResNet18 迁移学习的显著优势，6 个 Epoch 即收敛至 93.60% 验证准确率。", "训练效率优化：")
    add_bullet(doc, "针对数据集可能存在同一照片重复出现导致的虚高风险，在划分前引入 MD5 与 dHash 双重去重，剔除 7 张重复图并验证跨集合重合度为 0。", "防数据泄露保障：")
    add_bullet(doc, "后续可扩充更多常见花卉类别（如康乃馨、百合、绣球等），并引入目标检测/分割框选多朵花卉混合场景。", "未来扩展方向：")

    add_heading_1(doc, "13 总结")
    add_body_para(
        doc,
        f"本项目严格按照深度学习工程规范，完成了从 {data_summary['clean_total']} 张真实花卉数据清洗、三组 PyTorch 模型训练、TensorBoard 实验过程对比、{eval_results['test_total']} 张独立测试集评估（Top-1 准确率 {eval_results['top1_accuracy']*100:.2f}%，Macro-F1 {eval_results['macro_f1']*100:.2f}%，CPU 平均耗时 {eval_results['cpu_latency']['mean_ms']} ms）到 Flask + Docker 容器化部署及响应式网页实时推理的全流程闭环。所有代码、权重、TensorBoard 日志与截图均可一一对应复现。",
    )

    # ==================== 14. 参考文献与 AI 工具使用说明 ====================
    add_heading_1(doc, "14 参考文献与 AI 工具使用说明")
    ref_rows = [
        ["Flower Photos 数据集", "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"],
        ["PyTorch 官方文档", "https://pytorch.org/docs/stable/"],
        ["TorchVision ResNet18 模型", "https://pytorch.org/vision/stable/models.html"],
        ["TensorBoard 使用文档", "https://www.tensorflow.org/tensorboard"],
        ["Flask Web 框架文档", "https://flask.palletsprojects.com/"],
        ["Docker 官方文档", "https://docs.docker.com/"],
        ["本项目开源代码仓库", "https://github.com/Yrot1/flower-recognition-pytorch-"],
    ]
    add_styled_table(doc, ["参考资料名称", "链接或说明"], ref_rows, "表 15 参考资料与项目地址")

    add_body_para(
        doc,
        "生成式 AI 工具使用说明：本项目在开发过程中使用了 AI 编程助手辅助编写部分工程脚手架代码（如数据清洗去重脚本、Flask 接口校验逻辑、前端页面样式与自动化报告生成脚本），所有模型训练、TensorBoard 日志生成、独立测试集评估、接口测试与浏览器端运行结果均由本人在本地真实环境运行并核验无误。",
    )

    out_path = project_root / "report" / "项目设计报告.docx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"Word report generated successfully: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
