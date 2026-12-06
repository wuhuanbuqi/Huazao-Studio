# LoRA Trigger Registry

触发词格式：`<类型><品牌拼音首字母><两位序号>`，例如 `JFLL04`。

- `J` = 轿车 / 跑车
- `M` = MPV
- `S` = SUV
- `K` = 卡车
- 序号按品牌累计，从 `01` 开始，已用编号不复用。

> 本表记录已分配的编号（含已打标、待训练、已训练），不是训练完成数量。打标前先向用户确认触发词；若用户未指定，读取对应品牌的“下一个编号”，按车型选择 J/M/S/K 后生成，写完后更新本表。
>
> 早期训练集有未遵守当前规则的触发词（`AAD01`、`HPZ01`、`w3dg3ev`），已在备注中标出；历史 `.txt` 不因此改动。部分 SUV 历史上使用了 `J` 前缀（`JFLL02`、`JAWT01`、`JMJ03`），后续新编号按规则使用 `S`。

最后更新：2026-10-26

| 品牌 | 拼音 | 已用编号 | 下一个编号 | 已分配车型 / 备注 |
|---|---|---|---|---|
| 奥迪 | AD | 01 | 02 | 01 奥迪concept c（早期触发词 AAD01） |
| 标致 | BZ | 01 | 02 | 01 标致 RCZ Vision Concept（输出名：标致概念车） |
| 高合 | GH | 01 | 02 | 01 高合（早期触发词 HPZ01） |
| 名爵 | MJ | 01, 02, 03, 04 | 05 | 01 MGGO、02 MG07、03 MGF概念车（SUV 历史用 J 前缀）、04 MAZE Concept |
| 欧宝 | OB | 01 | 02 | 01 欧宝 STX |
| 特斯拉 | TSL | 01 | 02 | 01 特斯拉 roadster |
| 现代 | XD | 01 | 02 | 01 现代概念车（早期触发词 w3dg3ev） |
| 法拉利 | FLL | 01, 02, 03 | 04 | 01 Roma、02 Purosangue（SUV 历史用 J 前缀）、03 HC25 |
| 莲花 | LH | 01 | 02 | 01 Emeya |
| 迈凯轮 | MKL | 01 | 02 | 01 Artura Spider MCL39 |
| 阿维塔 | AWT | 01 | 02 | 01 阿维塔11（SUV 历史用 J 前缀） |
| 三菱 | SL | 01 | 02 | 01 Elevance Concept |
| 宝马 | BM | 01 | 02 | 01 Vision Alpina Concept |
| 斯巴鲁 | SBL | 01 | 02 | 01 Performance-E STI |
| 斯柯达 | SKD | 01, 02 | 03 | 01 Favorit Concept、02 Vision O |
| 奔驰 | BC | 01 | 02 | 01 Actros 2652（卡车 6x4 牵引车，K 前缀） |
| 理想 | LX | 01, 02 | 03 | 01 i9（归入 MPV）、02 MEGA（MPV） |
| 荣威 | RW | 01 | 02 | 01 光之翼 Vision-E Concept（SUV） |
| 雪佛兰 | XFL | 01 | 02 | 01 科迈罗敞篷（跑车） |
| DS | DS | 01 | 02 | 01 Taylor Made N°4 Concept（掀背/轿跑） |
| 丰田 | FT | 01 | 02 | 01 FT-CH Concept（小型掀背） |
| 尼桑 | NS | 01 | 02 | 01 IMQ Concept（跨界 SUV） |
| 雷克萨斯 | LKSS | 01 | 02 | 01 LS Concept（六轮 MPV） |
