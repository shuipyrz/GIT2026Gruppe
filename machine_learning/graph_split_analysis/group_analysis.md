# Graph 分组核查与划分影响

## 核查范围

重新读取当前 126 行 selected manifest，对每个 CSV 原始字节重新计算 SHA-256；系列按本次任务指定的名称和产品系列标识逐项筛选。`graph_groups.csv` 每个 Graph 恰好一行：`group_id` 表示必须绑定的硬分组（仅完全重复文件；其余 Graph 单独成组），`series_group_id` 表示可选的系列级候选分组。

## 完全重复文件核实

共 **4 个独立重复组**，包含 **10 个 Graph**。这是对上一报告的更正：此前把重复组数误写为 3；HQ100、HQ20、HQ300 是三个分别独立的重复组，加上 WRRL 共四组。

### DUP_01（2 个 Graph；SHA-256 `c4651708ee009d48efecd566e8563de10f583bd8e7565a6b0b9a5e361593dfaf`）

- `697b5ed3-231f-4772-8993-6bec288960c7` — Hochwasserrisikokarte - Anzahl der betroffenen Einwohner HQ100
- `23dc4c65-055c-4e8d-82b0-983aff93a7a9` — Hochwasserrisikokarte - Flächennutzung HQ100

### DUP_02（2 个 Graph；SHA-256 `1ab81735daa98ccda108bc0ea7e07552bf0be1bf52cad9b18d9cf6773cc78a05`）

- `2f2a588c-bec1-4c09-9642-7009fc59c938` — Hochwasserrisikokarte - Anzahl der betroffenen Einwohner HQ20
- `0a3b7615-0fd3-4518-8a75-73c6dcb4badd` — Hochwasserrisikokarte - Flächennutzung HQ20

### DUP_03（2 个 Graph；SHA-256 `9325299fb0f3139454d0ec836cdcdbf527ba23621b7228419c11e6e3c4f8459f`）

- `109311a4-08df-478e-adc5-4ee1b9622ab5` — Hochwasserrisikokarte - Anzahl der betroffenen Einwohner HQ300
- `44d2b522-9170-43a5-8ad4-aeb033534a42` — Hochwasserrisikokarte - Flächennutzung HQ300

### DUP_04（4 个 Graph；SHA-256 `8cc2e42ad0bdfc87457db7d886ff1901b007af37eb05661b0d78500542c93604`）

- `359d70b0-0d3f-47cf-94a8-c9b228ef1a5b` — WRRL: Ökologischer Zustand OWK 2022-2027 - Fische
- `4b84167a-3c46-41eb-8e2a-ed4e4d63b9d7` — WRRL: Ökologischer Zustand OWK 2022-2027 - Gesamt - Fließgewässer
- `300a9242-55d1-4e6e-9b39-9d8cb7ef3370` — WRRL: Ökologischer Zustand OWK 2022-2027 - Makrophyten Phytobenthos
- `385c9e4b-765b-4e5e-9f8d-20b2b6e7e38c` — WRRL: Ökologischer Zustand OWK 2022-2027 - Phytoplankton

## 七类数据系列

| series_group_id | Graph 数 | 判断类型 | 纳入依据与边界 |
|---|---:|---|---|
| SER_KUEK5 — Dresden KUEK5 | 14 | 明确系列 | 标题均明确属于 Katasterübersichtskarte (KUEK5) 产品族。 |
| SER_INFO_BF — Infoportal Barrierefreiheit | 8 | 明确系列 | 共享同一 Infoportal 产品名，子主题及入口图层名称形成明确系列。 |
| SER_WRRL — WRRL | 7 | 明确系列 | 共享 WRRL 与 OWK 2022–2027 产品系列标识；系列成员相似，但不代表所有源文件相同。 |
| SER_INSPIRE_SN — INSPIRE SN | 7 | 明确系列 | 共享 INSPIRE SN 系列标识。 |
| SER_HWRK — Hochwasserrisikokarte | 6 | 明确系列 | 共享同一洪水风险图系列名，按情景和主题区分。 |
| SER_HWPV — Hochwasservorsorge Dresden | 2 | 明确系列 | 共享 Dresden 洪水防护计划系列名，覆盖 Elbe 与二级水体。 |
| SER_KALT — Kaltluftvolumenstrom | 3 | 明确系列 | 同一特定变量在午夜、日出、日落时段的产品系列。 |

### SER_KUEK5 — Dresden KUEK5（14 个 Graph）

- `cab327cb-a273-4477-bf1b-157292e9214c` — Katasterübersichtskarte (KUEK5) - Verkehr, Brücken (unter Straßenbahntrassen)
- `98f35f4d-4a80-4044-a6dc-4078ab637d7c` — Katasterübersichtskarte (KUEK5) - Verkehr, Brücken (über Straßenbahntrassen)
- `232e24a8-cb02-48b1-8c83-0700534dd910` — Katasterübersichtskarte (KUEK5) - Gebäude (generalisiert)
- `875ff936-075a-46f6-84ab-a5b7454717e4` — Katasterübersichtskarte (KUEK5) - Gebäude (generalisiert), ausgewählte Beschriftungen
- `c829eed8-7cdc-4322-8a80-136b8726e144` — Katasterübersichtskarte (KUEK5) - Gebäude (generalisiert), ausgewählte Hausnummern
- `3908abe0-f511-4e23-b678-a768358e26e0` — Katasterübersichtskarte (KUEK5) - Gemarkungen
- `f538b3ea-90c5-480b-8f16-76f302446096` — Katasterübersichtskarte (KUEK5) - Gewässer, fließende
- `c76881fb-a4b3-47f7-aa5c-6d7f7e979e22` — Katasterübersichtskarte (KUEK5) - Gewässer, stehende
- `427adea1-9417-4c69-831d-428bd8cc4567` — Katasterübersichtskarte (KUEK5) - Gewässer, stehende - Beschriftung
- `608d4442-8b15-441f-9766-7594262b5112` — Katasterübersichtskarte (KUEK5) - Verkehr, Brücken
- `e8aef314-ff51-42a0-9c48-5e3985c51488` — Katasterübersichtskarte (KUEK5) - Verkehr, Fähren und Anlegestellen
- `7ab7e83c-23dd-4b15-a5bc-ce9a2e1bde0a` — Katasterübersichtskarte (KUEK5) - Verkehr, Straßenbahntrassen
- `e71e4b33-be55-49c7-b4bf-1bed2ecf9151` — Katasterübersichtskarte (KUEK5) - Verkehr, Verkehrswege (oben)
- `1f944fce-3828-4a60-ba47-152e6102a3cc` — Katasterübersichtskarte (KUEK5) - Verkehr, Verkehrswege (unten)

### SER_INFO_BF — Infoportal Barrierefreiheit（8 个 Graph）

- `9249685b-3d85-4ba5-9db9-14a8d0a49c42` — Infoportal Barrierefreiheit - Bildung: Hochschulen und Universitäten, Erwachsenenbildung, Bibliotheken
- `e747277c-f61d-4549-b7df-991df5c740f4` — Infoportal Barrierefreiheit - Bildung: Hochschulen und Universitäten, Erwachsenenbildung, Bibliotheken - Eingänge
- `ceb7baab-53ba-4052-9f17-bd6eca61627b` — Infoportal Barrierefreiheit - Bildung: Kinderbetreuung, Schulen, Berufsschulen
- `f252a4cd-1f4c-482e-be23-215d972aba2b` — Infoportal Barrierefreiheit - Bildung: Kinderbetreuung, Schulen, Berufsschulen - Eingänge
- `74e57316-067e-4ac3-b4b7-dc008c8d99e9` — Infoportal Barrierefreiheit - Freizeit & Tourismus & Kultur
- `761ed742-6c59-4766-8392-40a12e80eebf` — Infoportal Barrierefreiheit - Freizeit & Tourismus & Kultur - Eingänge
- `dbab359a-d656-4a4d-8471-debf9872061a` — Infoportal Barrierefreiheit - Verkehr
- `0ae9f6c0-703e-4358-946a-57be16bd07d5` — Infoportal Barrierefreiheit - Verkehr - Eingänge

### SER_WRRL — WRRL（7 个 Graph）

- `276c8197-8693-44bd-b40c-f6c922733d90` — WRRL: Ökologischer Zustand OWK 2022-2027 - Flussgebietsspezifische Schadstoffe
- `13590db3-cc0f-477b-964c-7b1e3ba37b57` — WRRL: Ökologischer Zustand OWK 2022-2027 - benthische wirbellose Fauna
- `359d70b0-0d3f-47cf-94a8-c9b228ef1a5b` — WRRL: Ökologischer Zustand OWK 2022-2027 - Fische；完全重复硬组 `DUP_04`
- `4b84167a-3c46-41eb-8e2a-ed4e4d63b9d7` — WRRL: Ökologischer Zustand OWK 2022-2027 - Gesamt - Fließgewässer；完全重复硬组 `DUP_04`
- `23c602bf-69f9-42f2-a4e1-7fdcb37ec9a4` — WRRL: Ökologischer Zustand OWK 2022-2027 - Gesamt - Standgewässer
- `300a9242-55d1-4e6e-9b39-9d8cb7ef3370` — WRRL: Ökologischer Zustand OWK 2022-2027 - Makrophyten Phytobenthos；完全重复硬组 `DUP_04`
- `385c9e4b-765b-4e5e-9f8d-20b2b6e7e38c` — WRRL: Ökologischer Zustand OWK 2022-2027 - Phytoplankton；完全重复硬组 `DUP_04`

### SER_INSPIRE_SN — INSPIRE SN（7 个 Graph）

- `60c5d1ed-757b-4842-95f4-0b4edf9e18f6` — INSPIRE SN Gewässernetz
- `3e725326-116b-4723-95fe-37250e89a4cb` — INSPIRE SN Bodenbedeckung
- `232d876c-2128-41b9-bc76-366be7d040ce` — INSPIRE SN Adressen
- `82df1e4c-81fd-4316-aa43-5b788b7e4961` — INSPIRE SN Bodennutzung
- `9f521fb4-6f38-4cec-90e6-4723383cbe19` — INSPIRE SN Gebäude
- `e3f312f7-d508-412c-8b85-6dad8f8315ed` — INSPIRE SN Geografische Bezeichnungen
- `cfb221a2-da7a-48a4-a264-46c279532410` — INSPIRE SN Verwaltungseinheiten

### SER_HWRK — Hochwasserrisikokarte（6 个 Graph）

- `697b5ed3-231f-4772-8993-6bec288960c7` — Hochwasserrisikokarte - Anzahl der betroffenen Einwohner HQ100；完全重复硬组 `DUP_01`
- `2f2a588c-bec1-4c09-9642-7009fc59c938` — Hochwasserrisikokarte - Anzahl der betroffenen Einwohner HQ20；完全重复硬组 `DUP_02`
- `109311a4-08df-478e-adc5-4ee1b9622ab5` — Hochwasserrisikokarte - Anzahl der betroffenen Einwohner HQ300；完全重复硬组 `DUP_03`
- `23dc4c65-055c-4e8d-82b0-983aff93a7a9` — Hochwasserrisikokarte - Flächennutzung HQ100；完全重复硬组 `DUP_01`
- `0a3b7615-0fd3-4518-8a75-73c6dcb4badd` — Hochwasserrisikokarte - Flächennutzung HQ20；完全重复硬组 `DUP_02`
- `44d2b522-9170-43a5-8ad4-aeb033534a42` — Hochwasserrisikokarte - Flächennutzung HQ300；完全重复硬组 `DUP_03`

### SER_HWPV — Hochwasservorsorge Dresden（2 个 Graph）

- `7636e47b-a5c4-4294-bcb9-1bed92591267` — Plan Hochwasservorsorge Dresden - Elbe, Defizitgebiete (Siedlungsbereiche mit verbleibendem Schutzgrad kleiner HQ100) 2010
- `a5881c63-5028-43cd-a03c-bafe86dfc900` — Plan Hochwasservorsorge Dresden - Gewässer 2. Ordnung, Defizitgebiete (Siedlungsbereiche mit verbleibendem Schutzgrad kleiner HQ100), 2010

### SER_KALT — Kaltluftvolumenstrom（3 个 Graph）

- `aee2721a-52e5-471b-ad0f-a3399bb45962` — Spezifischer Kaltluftvolumenstrom gegen Mitternacht [m³ pro m und s]
- `c3f2cba6-1d24-4f57-8715-ea831702f618` — Spezifischer Kaltluftvolumenstrom zu Sonnenaufgang [m³ pro m und s]
- `2bf12857-fc27-4e24-8d4f-c017f5a04a51` — Spezifischer Kaltluftvolumenstrom zu Sonnenuntergang [m³ pro m und s]

### “待人工确认”成员判断

本次七个指定系列均能根据明确的产品系列前缀或专名识别，因而标为“明确系列”；没有把只共享宽泛主题词的图纳入系列。系列相似不等于文件完全重复。若人工不接受某个系列作为切分约束，可在正式 split 前取消其 `series_group_id`；这不会影响 SHA-256 确认的硬组。`判断类型` 在 CSV 中对每个 Graph 标出“完全重复”或“明确系列”；未被指定系列覆盖且不重复的行标作“单图（无合并）”，避免误标为待确认。

## 对 88/19/19 划分的影响

| 分组口径 | 独立分组单位 | 最大组 | 对 88/19/19 的含义 |
|---|---:|---:|---|
| 仅 SHA-256 完全重复作为硬约束 | 120 | 4 | 可行；4 个硬组为 4、2、2、2 图，其余 116 图单独。Train/Validation/Test 仍可接近 88/19/19。 |
| 七个明确系列全部作为不可拆分组 | 86 | 14 | 数量上仍可行，但分配粒度变粗；最大 KUEK5 系列 14 图，能放进 19 图的 Validation 或 Test，但会占其约 74% 容量，显著限制其余图的选择。 |

七系列共覆盖 47 个 Graph，彼此不重叠；系列口径下其余 79 个 Graph 为单图单位，共 86 个组。此方案可保持总图数比例目标，但系列组大小不均，尤其 14 图 KUEK5 组可能导致 19 图集合在类别和发布机构构成上明显偏斜。应把“明确系列”理解为防泄漏候选约束，在用户确认后再决定是否全部作为硬约束。

## 分组建议

1. 把 4 个 SHA-256 相同文件组作为不可拆的硬约束。
2. 把七个 `series_group_id` 作为明确系列候选；其中 KUEK5 的 14 图大组需特别确认是否整体绑定。
3. 不因宽泛主题词或同一发布机构而强制合组。
4. 当前 CSV 中没有“待人工确认”系列成员；未识别为上述系列的 Graph 保持单图组。
5. 本报告和 CSV 不含 Train/Validation/Test 归属，正式 split 仍待人工确认。

## 文件与字段

`graph_groups.csv` 为完整 126 Graph 表。`group_id` 是硬约束单位；`series_group_id` 是系列候选约束。完全重复组成员各有一个共同 `group_id`；系列成员有共同的系列标识，但完全重复同时保留其硬组 ID。
