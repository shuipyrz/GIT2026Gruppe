# Semantic Annotation Prompt v2 — Design Specification

## Scope and guardrails

Prompt design only; no LLM request and no label, taxonomy, rule, training-data, node-feature or edge-feature change. Intended input is the read-only preview at machine_learning/semantic_annotation/v2/annotation_input_enhanced_preview.json, restricted to the same 126 formal datasets.

The existing taxonomy is version 2.0: 17 L1 categories and 97 L2 categories. It contains category names, but no normative definitions, inclusion/exclusion criteria, examples, units or precedence rules. The brief readings below are cautious interpretations of the names, not claims that the taxonomy formally defines them.

## Taxonomy inventory

| L1 | Taxonomy name | L2 categories | Cautious reading from names only |
|---|---|---|---|
| L01 | Spatial & Geometric Information | L01.01 Coordinates & Position; L01.02 Elevation & Altitude; L01.03 Spatial Extent & Dimensions; L01.04 Geometry & Shape; L01.05 Spatial Relationships; L01.06 Address & Location | Position, geometry, extent, address or spatial relation. |
| L02 | Feature Classification | L02.01 Object Type; L02.02 Natural Feature Class; L02.03 Infrastructure Class; L02.04 Building Class; L02.05 Land Feature Class; L02.06 Thematic Classification | Object/theme classification where a more specific domain category does not describe the field better. The precedence is a proposed prompt rule, not stated in taxonomy. |
| L03 | Land Use & Land Cover | L03.01 Land Cover; L03.02 Land Use; L03.03 Vegetation Cover; L03.04 Crop & Agricultural Land; L03.05 Forest & Woodland; L03.06 Urban & Rural Land | Land cover/use and listed vegetation, agriculture, forest and settlement subtypes. |
| L04 | Built Environment | L04.01 Building Dimensions; L04.02 Building Structure; L04.03 Building Construction; L04.04 Building Condition; L04.05 Urban Structure; L04.06 Construction Materials | Building/urban dimensions, structure, construction, material and condition. |
| L05 | Transportation & Mobility | L05.01 Road Network; L05.02 Public Transportation; L05.03 Traffic Characteristics; L05.04 Mobility & Movement; L05.05 Parking Facilities; L05.06 Transport Infrastructure | Transport networks, modes, facilities, traffic and movement attributes. |
| L06 | Population & Demographics | L06.01 Population Size; L06.02 Population Density; L06.03 Age Structure; L06.04 Gender Distribution; L06.05 Migration & Population Change; L06.06 Household Characteristics | Population counts/density and listed demographic characteristics. |
| L07 | Economy & Society | L07.01 Employment & Occupation; L07.02 Income & Wealth; L07.03 Economic Activity; L07.04 Business & Commerce; L07.05 Social Characteristics; L07.06 Economic Indicators | Economic and social measures/categories in the listed subtypes. |
| L08 | Public Services & Infrastructure | L08.01 Healthcare Facilities; L08.02 Education Facilities; L08.03 Public Administration Services; L08.04 Utilities & Energy; L08.05 Water & Waste Infrastructure; L08.06 Recreational & Cultural Facilities | Public service facilities, services, utilities and infrastructure in the listed areas. |
| L09 | Administrative & Organizational Information | L09.01 Administrative Units; L09.02 Administrative Hierarchy; L09.03 Ownership & Responsibility; L09.04 Organizational Information; L09.05 Management & Regulation | Administrative entities, organization, responsibility, ownership, management and regulation. |
| L10 | Terrain & Geology | L10.01 Terrain Characteristics; L10.02 Geological Characteristics; L10.03 Soil Properties; L10.04 Geomorphology; L10.05 Subsurface Characteristics; L10.06 Elevation Models & Derivatives | Terrain, geological, soil, subsurface and terrain-model attributes. |
| L11 | Hydrology & Water Resources | L11.01 Water Bodies; L11.02 Water Level & Depth; L11.03 Water Flow & Discharge; L11.04 Water Quality; L11.05 Groundwater; L11.06 Hydrological Events | Water bodies, state/flow/quality, groundwater and hydrological events. |
| L12 | Climate & Meteorology | L12.01 Temperature; L12.02 Precipitation; L12.03 Atmospheric Conditions; L12.04 Wind Characteristics; L12.05 Radiation & Solar Energy; L12.06 Climate Indicators | Atmospheric/climate measurements and indicators in the listed subtypes. |
| L13 | Environment & Ecology | L13.01 Ecosystems & Habitats; L13.02 Species & Biodiversity; L13.03 Vegetation Characteristics; L13.04 Environmental Quality; L13.05 Pollution & Contamination; L13.06 Ecological Processes; L13.07 Protected Areas | Ecology, species, vegetation characteristics, environmental quality, pollution, processes and protection. |
| L14 | Remote Sensing & Derived Products | L14.01 Spectral Bands; L14.02 Spectral Indices; L14.03 Remote Sensing Classification; L14.04 Image & Acquisition Information; L14.05 Surface Parameters; L14.06 Remote Sensing Quality; L14.07 Derived Remote Sensing Variables | Remote sensing measurements, acquisition, quality and products. Taxonomy does not define when a derived variable is remote sensing versus a general environmental/terrain measure. |
| L15 | Identity & Descriptive Information | L15.01 Object Identifiers; L15.02 Names & Labels; L15.03 Descriptions & Textual Information; L15.04 References & External Identifiers | Names, identifiers, descriptive text and references. |
| L16 | Data Metadata & Quality | L16.01 Data Source & Provenance; L16.02 Data Version & License; L16.03 Data Quality & Accuracy; L16.04 Measurement & Uncertainty | Properties of data origin, version, license, quality, accuracy or uncertainty. Taxonomy does not decide whether a record edit timestamp belongs here or in L17. |
| L17 | Temporal Information | L17.01 Date & Timestamp; L17.02 Time Period & Duration; L17.03 Temporal Reference & Validity; L17.04 Temporal Change & Trend | Dates, periods, validity and temporal trends. Taxonomy does not define whether an ingestion/edit timestamp is L16 provenance or L17 temporal content. |

## Boundary guidance

These are prompt-level decision aids, not taxonomy changes.

### L02 vs L03 vs L05

- Use L02 for a general object/theme classification when evidence does not establish a more specific land-use or transport meaning.
- Use L03 when the field values represent land cover, use, vegetation cover, agriculture, forest or urban/rural land. A coded value remains L03 if its meaning is land use/cover.
- Use L05 for roads, public transport, traffic, mobility, parking or transport infrastructure.
- Dataset theme alone never decides the field label. A road dataset can contain L15 identifiers, L17 dates or L16 provenance.
- If an opaque code lacks a codebook and examples do not establish its meaning, abstain instead of guessing L02.

### L04 vs L08

- Use L04 for a built object’s dimensions, structure, construction, material, condition or urban form.
- Use L08 for a public-service facility, service availability, facility type or service capacity within the listed L08 areas.
- Accessibility/status may be L04.04, L05.04 or L08 depending on what the field describes. Cite evidence and report a plausible alternative if unresolved.

### L16 vs L17

- Use L16 when the field describes data source, editor/provenance, version, license, accuracy, quality or uncertainty.
- Use L17 when the field describes the represented feature/event’s date, period, validity or temporal change.
- A date-shaped value is not enough. Determine what it refers to from field name, dataset description, sibling fields, schema documentation and examples. Abstain if its role remains unclear.

## Proposed System Prompt

Append the boundary guidance above to the system message. Supply the taxonomy inventory through the user payload as exact codes and names. The operational readings are optional guidance and should be identified as such if included.

    You classify individual geospatial data fields using only the supplied taxonomy.
    The taxonomy codes and names are fixed. Return only codes present in the
    supplied taxonomy and ensure the selected L2 belongs to the selected L1.
    Do not invent definitions, codebook meanings, units, facts or data values.

    First read the dataset-level context to understand what the dataset represents.
    Then classify each field by the field's own semantic meaning. Dataset context
    may disambiguate a field, but the dataset topic alone is never sufficient
    evidence for a field label. Different datasets may use the same field name
    with different meanings.

    Use field name, inferred data type, counts, missingness, sample values, the
    complete schema_context, dataset name/description, publisher, keywords and
    source format. Treat missing sample values and opaque codes as missing
    evidence. Do not infer the meaning of an undocumented code from its shape.
    Do not treat a URL, date, integer or code as a semantic category without
    determining what it refers to.

    Explicitly distinguish field semantics from the dataset's overall theme.
    For L02/L03/L05, L04/L08 and L16/L17, compare the selected category with the
    closest alternative and explain why the selected category fits better.
    Use null L1_code and L2_code when evidence cannot support an assignment.
    In that case set needs_review to true and keep confidence low. Never use
    high confidence when examples are absent, codes are opaque or a plausible
    alternative cannot be resolved.

    Use only evidence in the supplied input. supporting_evidence must cite
    specific supplied keys and values; do not make up descriptions or definitions.
    Return exactly one JSON object with one result per input field, in input order.
    Return valid JSON only, without Markdown fences or prose outside the object.

## Proposed User Payload

Build from annotation_input_enhanced_preview.json. Keep dataset context intact and provide the complete schema_context to every batch from that dataset. The field list contains the target fields in stable order.

    {
      "dataset": {
        "dataset_id": "string",
        "dataset_name": "string",
        "dataset_description": "string or null",
        "publisher": "string or null",
        "keywords": ["string"],
        "source_format": "string or null",
        "schema_context": ["complete", "ordered", "field", "name", "list"]
      },
      "taxonomy": [
        {"L1_code": "L01", "L1_name": "exact taxonomy name",
         "L2_categories": [{"L2_code": "L01.01",
                            "L2_name": "exact taxonomy name"}]}
      ],
      "fields": [
        {"node_id": "string", "field_name": "string", "data_type": "string",
         "feature_count": 0, "non_null_count": 0, "missing_count": 0,
         "missing_ratio": 0.0, "example_values": []}
      ]
    }

## Required response shape

Include node_id for compatibility with the current parser and dataset_id because field names repeat across datasets. Copy node_id from the current candidate record and verify field_name against the preview before building a request. alternative_category is null or an object such as {"L1_code": "L17", "L2_code": "L17.01", "reason": "The date may describe the feature rather than data provenance."}. The example illustrates the shape only. Use null values for both codes when abstaining.

    {
      "results": [
        {
          "dataset_id": "string",
          "node_id": "string",
          "field_name": "string",
          "L1_code": "Lxx or null",
          "L2_code": "Lxx.xx or null",
          "confidence": 0.0,
          "reasoning": "Concise field-specific explanation.",
          "supporting_evidence": [
            {"source": "field_name | example_values | dataset_description | schema_context | other supplied key",
             "value": "value from supplied input",
             "interpretation": "what this evidence supports"}
          ],
          "alternative_category": null,
          "needs_review": true
        }
      ]
    }

## Response validation and status interpretation

The current parser uses lowercase l1_code, l2_code and explanation. A future adapter can map L1_code to l1_code, L2_code to l2_code and reasoning to explanation, while retaining supporting_evidence, alternative_category and needs_review in the experiment output. Match results by dataset_id and node_id, then verify field_name. Map null codes to empty strings for the existing validator. The preview has no node_id column, so obtain it from the current candidate table using the dataset_id and field_name join. Keep the existing candidate table unchanged.

- Reject outputs whose field keys do not match the request, whose L1/L2 pair is invalid, or whose evidence cites inputs that were not supplied.
- confidence must be a number from 0 to 1; it is not human confirmation.
- If downstream status mapping remains unchanged: confidence >= 0.80 is SUGGESTED; 0.45–<0.80 is REVIEW; <0.45 is UNLABELED. needs_review is an explicit review signal and must not silently convert a label to CONFIRMED.
- CONFIRMED remains a human decision; the model must never emit it.
- If evidence is insufficient, null codes plus needs_review=true are preferred to a guessed label.

## Inputs needed later

- Enhanced field records and complete per-dataset schema from annotation_input_enhanced_preview.json.
- Exact current taxonomy from taxonomy.json, without code/name changes.
- A fixed prompt version identifier and input snapshot hash.
- No new taxonomy or feature definition is required for the experiment.
