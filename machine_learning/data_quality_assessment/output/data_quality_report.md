# OSM GeoJSON Data Quality Assessment

本报告为只读统计。字段来自 `properties.tags`，`properties.id` 不视为 Tag。Frequency 按 key 出现的 Feature 计；Presence/Missing Ratio 按具有非空值的 Feature 计，Value 级指标排除 null、NaN、空字符串和纯空格。

## Dataset Summary

| Dataset | Features | Unique keys | Tag occurrences | Avg tags / feature | Median | Min–max | No tags | Exactly 1 tag | ID only, no tags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| amenities | 2000 | 483 | 16497 | 8.248500 | 6.0 | 1–62 | 0 | 60 (3.0%) | 0 |
| buildings | 2000 | 278 | 15303 | 7.651500 | 8.0 | 1–53 | 0 | 90 (4.5%) | 0 |
| landuse | 2000 | 159 | 3814 | 1.907000 | 1.0 | 1–35 | 0 | 1257 (62.8%) | 0 |
| leisure | 2000 | 232 | 7404 | 3.702000 | 3.0 | 1–32 | 0 | 267 (13.4%) | 0 |
| natural | 2000 | 52 | 4725 | 2.362500 | 2.0 | 1–13 | 0 | 183 (9.2%) | 0 |

## 属性频率与稀疏性

稀疏字段按出现不超过 5 条 Feature 描述，不据此删除字段。
- **amenities**：483 个字段；稀疏字段 298 个（61.7%）；频率分布 once=193，2–5=105，6–20=91，21–100=55，>100=39。
- **buildings**：278 个字段；稀疏字段 178 个（64.0%）；频率分布 once=103，2–5=75，6–20=49，21–100=30，>100=21。
- **landuse**：159 个字段；稀疏字段 115 个（72.3%）；频率分布 once=66，2–5=49，6–20=25，21–100=16，>100=3。
- **leisure**：232 个字段；稀疏字段 156 个（67.2%）；频率分布 once=91，2–5=65，6–20=43，21–100=17，>100=16。
- **natural**：52 个字段；稀疏字段 33 个（63.5%）；频率分布 once=25，2–5=8，6–20=9，21–100=6，>100=4。

## Feature Completeness

| Dataset | 0 tags | 1 tag | 2–3 tags | 4–5 tags | >5 tags |
|---|---:|---:|---:|---:|---:|
| amenities | 0 (0.0%) | 60 (3.0%) | 286 (14.3%) | 510 (25.5%) | 1144 (57.2%) |
| buildings | 0 (0.0%) | 90 (4.5%) | 199 (10.0%) | 454 (22.7%) | 1257 (62.8%) |
| landuse | 0 (0.0%) | 1257 (62.8%) | 548 (27.4%) | 84 (4.2%) | 111 (5.5%) |
| leisure | 0 (0.0%) | 267 (13.4%) | 1052 (52.6%) | 382 (19.1%) | 299 (14.9%) |
| natural | 0 (0.0%) | 183 (9.2%) | 1639 (82.0%) | 97 (4.9%) | 81 (4.0%) |

## 有效值与后续 Node Features

- **amenities**：283 个字段非空值少于 5 个；60 个字段至少有 20 个非空值但唯一值比例不高于 10%；标识符字段不计算连续数值统计：TMC:cid_58:tabcd_1:LocationCode, addr:postcode, contact:postcode, openGeoDB:community_identification_number, openGeoDB:is_in_loc_id, openGeoDB:license_plate_code, openGeoDB:loc_id, payment:qr_code, postal_code, ref, ref:vatin。
- **buildings**：165 个字段非空值少于 5 个；16 个字段至少有 20 个非空值但唯一值比例不高于 10%；标识符字段不计算连续数值统计：addr:postcode, alt_ref, loc_ref, old_ref, payment:qr_code, ref, ref:lfd, ref:vatin。
- **landuse**：110 个字段非空值少于 5 个；6 个字段至少有 20 个非空值但唯一值比例不高于 10%；标识符字段不计算连续数值统计：addr:postcode, ref:EU:ENTSOE_EIC, ref:gerit。
- **leisure**：147 个字段非空值少于 5 个；14 个字段至少有 20 个非空值但唯一值比例不高于 10%；标识符字段不计算连续数值统计：addr:postcode, loc_ref, payment:qr_code, ref, ref_ft。
- **natural**：32 个字段非空值少于 5 个；8 个字段至少有 20 个非空值但唯一值比例不高于 10%；标识符字段不计算连续数值统计：ref。

少量有效值会使均值、标准差或分位数不稳定或不可用；高缺失字段的统计特征可能由少数记录主导。低唯一值比例可能表示值集中或字段近似常量，降低节点统计特征的区分度。数据集属性丰富程度不同，也会导致各图中节点统计信息覆盖不均。数值统计仅采用有限数值和可解析的数字字符串，空值、布尔值及不能解析的值不参与，并通过 parseable/unparseable 计数保留审计信息。字段名表明为 ID、PLZ、邮编、代码或编号的字段保留 parseable 计数用于审计，但不计算最小值、最大值、均值和标准差；不会转换原始值或类型。
