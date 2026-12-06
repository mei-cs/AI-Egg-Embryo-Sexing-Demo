<img width="1920" height="1140" alt="image" src="https://github.com/user-attachments/assets/c82b9214-c6d5-480c-9bbb-f09b3781c40d" />鸡蛋胚胎性别识别系统（AI Egg Embryo Sexing Demo）

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)

> **在线 Demo**：https://egg-embryo-sexing-99587.app.workbuddy.host/?sharecode=X75JJE77DT （演示账号：`demo / 123456`）
> **项目定位**：AI 应用概念验证（PoC）与全栈工程实践——价值在于**从想法到上线的完整交付链路**，识别结果仅供演示，不作为真实鉴定结论。

基于照蛋图像（透光检测）的种蛋胚胎性别识别 Web 系统：**上传暗光透光照蛋图 → 图像分割与特征提取 → 双模型软融合预测 → 可视化结果与历史管理**。



---

## 🥚 为什么做这个项目

蛋鸡养殖中，公雏没有产蛋价值，孵化后分拣公母是行业长期痛点——传统"翻肛鉴别"只能在出雏后进行，成本高且依赖熟练技工。如果在**照蛋阶段**（孵化早期透光检查）就能通过蛋内血管网络形态预判雌雄，就能提前分拣、显著降低孵化成本。学术界已有相关研究（见[参考](#-参考)），本项目将这一场景落地为一个**可交互、可访问的 Web 产品原型**，完整走通「需求构思 → 算法管线 → 前后端开发 → 部署上线」全流程。

## ✨ 项目亮点

- **端到端图像管线**：灰度化 → 中值/高斯滤波 → CLAHE 对比度增强 → Otsu 蛋体定位 → 自适应阈值血线分割 → 形态学去噪，纯 OpenCV 实现，无深度学习依赖
- **15 维可解释特征体系**：蛋体形态（5 项）+ 血管网络（5 项）+ GLCM 血线纹理（5 项），每个结果附带完整特征明细
- **双模型软融合**：随机森林（形态/纹理）× SVM-RBF（血管），按血管密度经 sigmoid 函数自动加权路由 `w = sigmoid((vd − 0.0483) × 60)`
- **完整工程能力**：HMAC-SHA256 无状态签名鉴权（Cookie / Bearer 双通道）、PBKDF2 密码哈希、上传图片合规校验、SQLite 历史记录
- **有测试**：鉴权回归测试（12 项断言）、端到端冒烟测试、图像管线单元测试
- **AI 辅助开发**：项目全程借助 AI 编程工具完成，是"个人开发者 + AI"高效交付模式的一次实践

## 🎯 系统流程

```
用户上传照蛋图
      │
      ▼
┌─────────────┐   不合规（证件照/截图/普通蛋照）→ 拒绝并说明原因
│  合规校验    │────────（暗光透照 + 橙红色相启发式判据）
└─────────────┘
      │ 通过
      ▼
┌─────────────┐
│  图像预处理  │  滤波 → CLAHE → Otsu 蛋体定位 → 血线分割 → 形态学去噪
└─────────────┘
      │
      ▼
┌─────────────┐
│  特征提取    │  15 维：形态 5 + 血管 5 + GLCM 纹理 5
└─────────────┘
      │
      ├──────────────┬──────────────┐
      ▼              │              ▼
┌───────────┐        │       ┌───────────┐
│  Model A   │        │       │  Model B   │
│ 随机森林    │        │       │  SVM-RBF   │
│ (形态/纹理) │        │       │  (血管)     │
└───────────┘        │       └───────────┘
      │              │              │
      └──────┐       │       ┌──────┘
             ▼       ▼       ▼
        ┌─────────────────────┐
        │  sigmoid 软路由融合   │  血管密度越高，Model B 权重越大
        └─────────────────────┘
                  │
                  ▼
     性别判定 + 置信度 + 血管分割可视化 + 历史记录入库
```

## 📖 功能列表

| 功能 | 说明 |
|------|------|
| 用户系统 | 注册 / 登录，HMAC-SHA256 签名令牌（Cookie 优先 + Authorization 兜底） |
| 图片上传识别 | 拖拽/选择上传，auto / candling / morphology 三种预测模式 |
| 上传合规校验 | 自动拒绝非照蛋图（证件照、截图、白底蛋照等），给出拒绝原因 |
| 双模型软融合 | 按血管密度自动路由，前端展示路由依据与两模型各自概率 |
| 结果可视化 | 原图 + 血管分割叠加图 + 血线掩码、15 项特征明细、像素统计 |
| 历史记录 | 识别历史列表、详情查看、单条删除 |
| 技术介绍页 | `/tech` 静态技术文档页 |

## 🛠 技术栈

- **后端**：Python 3.10+ / Flask 3
- **图像处理**：OpenCV（分割、形态学、CLAHE、连通域分析）
- **机器学习**：scikit-learn（RandomForest + SVM-RBF，joblib 持久化）
- **数据存储**：SQLite（用户、历史记录），文件系统（上传图片）
- **前端**：原生 HTML / CSS / JavaScript（无框架，Fetch API）
- **部署**：单端口 Flask 服务（`$PORT` + 0.0.0.0），可直接容器化或托管

## 📁 项目结构

```
AI-Egg-Embryo-Sexing-Demo/
├── app.py                  # Flask 主应用：路由、鉴权、预测接口、历史管理
├── requirements.txt        # Python 依赖清单
├── train_model.py          # 模型训练脚本（需先准备训练数据集，见下文）
├── core/                   # 核心算法包
│   ├── preprocess.py       # 预处理：滤波/CLAHE/Otsu 蛋体定位/血线分割
│   ├── features.py         # 15 维特征提取（形态 + 血管 + GLCM 纹理）
│   ├── classifier.py       # 双模型加载与软融合预测逻辑
│   ├── synth.py            # 合成照光图生成器（模拟训练数据来源）
│   └── verify_candling.py  # 上传图片合规校验（亮区占比 + 橙红色相占比）
├── models/                 # 预训练模型（仓库内置，开箱即用）
│   ├── model_A_real.joblib   # Model A：随机森林
│   ├── model_B_vessel.joblib # Model B：SVM-RBF
│   └── model_meta.json       # 训练元信息（CV 成绩、路由阈值等）
├── templates/
│   ├── index.html          # 主页面（登录/上传/结果/历史）
│   └── tech.html           # 技术介绍页
├── static/
│   ├── css/style.css       # 全站样式
│   ├── js/app.js           # 前端逻辑（登录态、上传、结果渲染、历史）
│   └── samples/            # 3 张真实照蛋示例图（内置演示用）
├── test_auth.py            # 鉴权双通道回归测试（12 项断言）
├── smoke_test.py           # 端到端冒烟测试（注册→预测→历史→页面）
├── test_pipeline.py        # 图像管线单元测试
├── experiment_A.py / experiment_A2.py  # 模型 A 特征/参数实验脚本
├── probe_features.py       # 合规校验阈值校准工具（正负例特征统计）
├── make_samples.py / search_seeds.py / verify_samples.py  # 合成示例图工具链
├── download_data.py / download_tarball.py  # 公开数据集下载辅助脚本
└── .gitignore
```

## 🚀 快速开始

```bash
# 1. 克隆并进入项目
git clone https://github.com/mei-cs/AI-Egg-Embryo-Sexing-Demo.git
cd AI-Egg-Embryo-Sexing-Demo

# 2. 创建虚拟环境（推荐 Python 3.10+）
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. 安装依赖
pip install -r requirements.txt

# 4. 启动
python app.py                  # 默认 http://127.0.0.1:5000
```

> 📌 **关于 `127.0.0.1:5000`**：`127.0.0.1`（localhost）指的是**你自己这台电脑**，不是互联网上的公共网址。只有当你按上面步骤在自己电脑上跑起 `python app.py` 后，才能在本机浏览器打开它做本地测试。**别人（包括面试官）点这个地址是打不开的**——想直接在线体验，请用文档顶部的「在线 Demo」链接。

本地启动后，在浏览器访问 `http://127.0.0.1:5000`，使用演示账号 `demo / 123456` 登录（首次启动自动创建），或注册新账号。首次启动会自动在 `data/` 下生成数据库与签名密钥。

**运行测试**：

```bash
python test_auth.py     # 鉴权回归（12 项断言）
python smoke_test.py    # 端到端冒烟测试
python test_pipeline.py # 图像管线单元测试
```

**重新训练模型**（可选）：训练数据集不随仓库分发。准备好 `data/raw/` 下的图像与标注后运行 `python train_model.py`，产物覆盖 `models/`。

## ⚠️ 当前限制与诚实声明

本项目是概念验证（PoC），识别精度未经真实场景验证，**输出结果不可用于实际孵化生产决策**：

1. **训练数据为程序合成**：训练集由 `core/synth.py` 按预设的雌雄形态/血管参数分布生成，不是真实孵化场标注数据，模型对真实照片的表现未经验证。
2. **Model A 接近随机**：交叉验证准确率约 60.4%，仅略高于随机基线。
3. **Model B 成绩不可外推**：91.6% 的交叉验证成绩是"用合成图考合成图"，不代表真实照片上的准确率。
4. **血管分割对真实照片可能失效**：分割参数按合成图对比度调校，真实手机照蛋图上血线提取可能失败，此时预测主要依赖形态模型。
5. **合规校验为启发式规则**：亮区占比 + 橙红色相判据，非深度学习方案。

## 🔭 Roadmap

- [ ] **真实标注数据集**：与孵化场合作，采集数千张照蛋图并追踪出雏性别作为真值标注
- [ ] **标准化采集协议**：暗箱、固定光源与曝光、固定拍摄距离，消除光照差异
- [ ] **深度学习模型**：以 CNN（ResNet / EfficientNet 迁移学习）替代"手工特征 + 传统 ML"，端到端学习血管形态
- [ ] **分割模块重构**：用 U-Net 等分割网络替代自适应阈值，使血线提取对真实照片鲁棒
- [ ] **结果可解释性**：Grad-CAM 热力图替代特征表格
- [ ] **工程化**：Docker 化部署、CI 测试、对象存储替换本地文件系统

## 📚 参考

- MDPI *Animals* (2025)：种蛋图像形态学特征与胚胎性别
- 祝志慧等，《基于种蛋图像血线特征和深度置信网络的早期鸡胚雌雄识别》，**农业工程学报**, 2018, 34(6)
- CSDN 技术博客《给鸡蛋做"B超"：用 Python 破解胚胎性别密码》（灰度化 + 自适应阈值思路）

---

> 💡 这是一个本科计算机背景下的个人独立项目：从一个行业痛点出发，用 AI 辅助开发把想法变成可运行的在线产品。欢迎 Issue / Star / 交流。
