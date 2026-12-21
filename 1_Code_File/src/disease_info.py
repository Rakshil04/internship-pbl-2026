"""Agronomic knowledge base mapping PlantVillage class IDs to actionable guidance."""

from __future__ import annotations

from typing import Dict, List


DISEASE_DATABASE: Dict[str, Dict[str, object]] = {
    "Tomato___healthy": {
        "display_name": "Tomato — Healthy",
        "crop": "Tomato",
        "condition": "Healthy",
        "status": "Healthy",
        "severity": "None",
        "pathogen": "None detected",
        "description": (
            "The leaf shows uniform chlorophyll pigmentation, intact margins, "
            "and no visible fungal lesions, chlorosis, or necrotic spots."
        ),
        "symptoms": [
            "Even green coloration across the leaf lamina",
            "No concentric rings, dark blotches, or powdery residue",
            "Firm, undistorted leaf edges and clear primary veins",
        ],
        "organic_treatment": [
            "No treatment required — continue balanced organic fertilization.",
            "Apply compost tea or seaweed extract periodically to sustain plant vigor.",
        ],
        "chemical_treatment": [
            "No chemical intervention required.",
        ],
        "prevention": [
            "Maintain adequate spacing between plants for airflow.",
            "Water at the base of the plant to keep foliage dry.",
            "Inspect leaves weekly for early signs of pests or fungal infection.",
        ],
    },
    "Tomato___Early_blight": {
        "display_name": "Tomato — Early Blight",
        "crop": "Tomato",
        "condition": "Early Blight",
        "status": "Diseased",
        "severity": "Moderate",
        "pathogen": "Alternaria solani (Fungus)",
        "description": (
            "A common fungal disease characterized by dark brown circular spots "
            "with concentric 'target-board' rings, typically surrounded by yellow chlorotic halos."
        ),
        "symptoms": [
            "Concentric dark brown rings ('bullseye' pattern) on older lower leaves",
            "Yellow halo surrounding necrotic lesions",
            "Premature leaf yellowing and defoliation if untreated",
        ],
        "organic_treatment": [
            "Prune and destroy heavily infected lower leaves immediately.",
            "Apply neem oil or copper-based organic fungicide every 7–10 days.",
            "Use Bacillus subtilis bio-fungicide sprays as a safe foliar protectant.",
        ],
        "chemical_treatment": [
            "Apply chlorothalonil, mancozeb, or azoxystrobin per label directions.",
            "Rotate fungicide FRAC groups to prevent pathogen resistance.",
        ],
        "prevention": [
            "Practice 2–3 year crop rotation away from nightshades.",
            "Mulch soil surface to prevent splash-borne spore transfer.",
            "Use drip irrigation instead of overhead watering.",
        ],
    },
    "Tomato___Late_blight": {
        "display_name": "Tomato — Late Blight",
        "crop": "Tomato",
        "condition": "Late Blight",
        "status": "Diseased",
        "severity": "High",
        "pathogen": "Phytophthora infestans (Oomycete)",
        "description": (
            "A rapidly spreading, destructive disease thriving in cool, wet weather. "
            "Produces large irregular dark water-soaked patches that can collapse foliage rapidly."
        ),
        "symptoms": [
            "Large, irregular dark olive-to-black water-soaked blotches",
            "Rapidly expanding necrotic margins that turn brown and papery",
            "White fuzzy sporangia growth under leaf surfaces in high humidity",
        ],
        "organic_treatment": [
            "Remove and bag infected plant tissue immediately (do not compost).",
            "Apply fixed copper fungicide preventatively before wet weather.",
        ],
        "chemical_treatment": [
            "Use targeted oomycete fungicides (e.g., mandipropamid, dimethomorph, or cymoxanil).",
            "Follow strict pre-harvest interval (PHI) instructions on the label.",
        ],
        "prevention": [
            "Plant blight-resistant tomato cultivars.",
            "Ensure wide spacing and good greenhouse ventilation.",
            "Monitor local humidity/rainfall alerts during cool seasons.",
        ],
    },
    "Tomato___Leaf_Mold": {
        "display_name": "Tomato — Leaf Mold",
        "crop": "Tomato",
        "condition": "Leaf Mold",
        "status": "Diseased",
        "severity": "Moderate",
        "pathogen": "Passalora fulva (Fungus)",
        "description": (
            "A fungal disease common in humid environments and greenhouses. "
            "Causes pale yellow upper-leaf patches with velvety olive-green to grayish mold underneath."
        ),
        "symptoms": [
            "Pale greenish-yellow irregular patches on the upper leaf surface",
            "Olive-green to grayish-brown velvety fungal growth on the underside",
            "Leaves eventually curl, wither, and drop prematurely",
        ],
        "organic_treatment": [
            "Improve airflow immediately by pruning dense inner foliage.",
            "Apply potassium bicarbonate or sulfur/copper-based organic sprays.",
        ],
        "chemical_treatment": [
            "Apply difenoconazole, chlorothalonil, or mancozeb as recommended locally.",
        ],
        "prevention": [
            "Keep relative humidity below 85% using ventilation or fans.",
            "Avoid wetting leaves during irrigation.",
            "Sanitize trellises, stakes, and greenhouse surfaces between seasons.",
        ],
    },
    "Potato___Early_blight": {
        "display_name": "Potato — Early Blight",
        "crop": "Potato",
        "condition": "Early Blight",
        "status": "Diseased",
        "severity": "Moderate",
        "pathogen": "Alternaria solani (Fungus)",
        "description": (
            "Fungal leaf spot disease causing dark brown angular-to-circular lesions "
            "with distinct concentric rings across stressed or maturing potato foliage."
        ),
        "symptoms": [
            "Dark brown lesions with concentric rings limited by major veins",
            "Surrounding yellowing of adjacent leaf tissue",
            "Reduced photosynthetic area leading to smaller tubers",
        ],
        "organic_treatment": [
            "Remove severely spotted lower leaves to slow spore spread.",
            "Apply organic copper hydroxide or neem-based foliar protectants.",
        ],
        "chemical_treatment": [
            "Apply azoxystrobin, boscalid, or chlorothalonil at recommended intervals.",
        ],
        "prevention": [
            "Maintain optimal nitrogen and potassium nutrition to reduce plant stress.",
            "Rotate potatoes with non-solanaceous crops (cereals, legumes).",
            "Destroy crop debris after harvest to eliminate overwintering spores.",
        ],
    },
    "Potato___Late_blight": {
        "display_name": "Potato — Late Blight",
        "crop": "Potato",
        "condition": "Late Blight",
        "status": "Diseased",
        "severity": "High",
        "pathogen": "Phytophthora infestans (Oomycete)",
        "description": (
            "A severe oomycete blight responsible for devastating yield losses if unchecked. "
            "Dark purplish-black wet lesions expand aggressively during cool, misty periods."
        ),
        "symptoms": [
            "Dark brown to purplish-black water-soaked blotches starting near leaf tips",
            "Pale green halos merging into wide necrotic areas",
            "Rapid canopy collapse under wet, cool conditions",
        ],
        "organic_treatment": [
            "Eliminate infected plants promptly to prevent tuber contamination.",
            "Use protective copper sprays before forecasted cool, damp weather.",
        ],
        "chemical_treatment": [
            "Apply systemic/translaminar oomycete fungicides such as fluopicolide or mandipropamid.",
            "Alternate active ingredients to maintain efficacy.",
        ],
        "prevention": [
            "Use certified disease-free seed tubers only.",
            "Hill soil adequately around stems to shield developing tubers.",
            "Destroy volunteer potato plants and cull piles early.",
        ],
    },
    "Pepper__bell___Bacterial_spot": {
        "display_name": "Bell Pepper — Bacterial Spot",
        "crop": "Bell Pepper",
        "condition": "Bacterial Spot",
        "status": "Diseased",
        "severity": "Moderate",
        "pathogen": "Xanthomonas perforans / X. euvesicatoria (Bacterium)",
        "description": (
            "A bacterial leaf disease presenting as numerous small, dark brown-to-black "
            "angular spots, frequently edged with subtle yellow chlorotic margins."
        ),
        "symptoms": [
            "Small dark brown or black angular spots scattered over the leaf",
            "Water-soaked appearance on newer lesions with faint yellow halos",
            "Coalescing lesions leading to ragged edges and heavy leaf drop",
        ],
        "organic_treatment": [
            "Remove infected foliage during dry conditions only (avoid spreading bacteria when wet).",
            "Spray fixed copper combined with organic bactericides/OMRI-listed protectants.",
        ],
        "chemical_treatment": [
            "Copper-mancozeb tank mixes or acibenzolar-S-methyl can suppress spread.",
            "Note: antibiotics are restricted in many regions — consult local agronomy guidelines.",
        ],
        "prevention": [
            "Use pathogen-free, certified seeds and resistant cultivars.",
            "Avoid working in the field when leaves are wet.",
            "Sanitize pruning tools between plants using 70% isopropyl alcohol or bleach solution.",
        ],
    },
    "Pepper__bell___healthy": {
        "display_name": "Bell Pepper — Healthy",
        "crop": "Bell Pepper",
        "condition": "Healthy",
        "status": "Healthy",
        "severity": "None",
        "pathogen": "None detected",
        "description": (
            "The bell pepper leaf displays a glossy, deep green surface free of bacterial spots, "
            "fungal patches, or nutrient chlorosis."
        ),
        "symptoms": [
            "Smooth, glossy deep green lamina",
            "Well-defined symmetrical midrib and lateral veins",
            "No dark spots, water-soaked margins, or curling",
        ],
        "organic_treatment": [
            "No treatment required — maintain steady watering and organic mulch.",
        ],
        "chemical_treatment": [
            "No chemical intervention required.",
        ],
        "prevention": [
            "Maintain consistent soil moisture to prevent physiological stress.",
            "Provide moderate spacing for sunlight penetration and air circulation.",
            "Monitor undersides of leaves routinely for aphids or spider mites.",
        ],
    },
}


def parse_class_name(class_name: str) -> Dict[str, str]:
    """Parse any PlantVillage-style class label into readable crop & condition strings."""
    if "___" in class_name:
        crop_raw, cond_raw = class_name.split("___", 1)
    elif "__" in class_name:
        crop_raw, cond_raw = class_name.split("__", 1)
    else:
        crop_raw, cond_raw = "Plant", class_name

    crop = crop_raw.replace("__", " ").replace("_", " ").strip().title()
    condition = cond_raw.replace("_", " ").strip().title()
    return {"crop": crop, "condition": condition}


def get_disease_info(class_name: str) -> Dict[str, object]:
    """Return detailed agronomic info for known classes, or sensible fallback for any PlantVillage label."""
    if class_name in DISEASE_DATABASE:
        return DISEASE_DATABASE[class_name]

    parsed = parse_class_name(class_name)
    is_healthy = "healthy" in class_name.lower()
    display_name = f"{parsed['crop']} — {parsed['condition']}"
    return {
        "display_name": display_name,
        "crop": parsed["crop"],
        "condition": parsed["condition"],
        "status": "Healthy" if is_healthy else "Diseased",
        "severity": "None" if is_healthy else "Moderate (Verify)",
        "pathogen": "None detected" if is_healthy else "Consult local extension office",
        "description": (
            f"The leaf appears healthy for {parsed['crop']}."
            if is_healthy
            else f"Detected possible {parsed['condition']} on {parsed['crop']}. Confirm symptoms visually or with an agronomist."
        ),
        "symptoms": (
            ["Uniform green pigmentation without visible lesions."]
            if is_healthy
            else ["Localized discoloration, spotting, or irregular lesion texture."]
        ),
        "organic_treatment": (
            ["No treatment required; continue regular plant care."]
            if is_healthy
            else ["Remove heavily affected leaves and improve air circulation.", "Consider OMRI-listed copper or neem protectants after confirming pathogen type."]
        ),
        "chemical_treatment": (
            ["No chemical intervention required."]
            if is_healthy
            else ["Select a targeted fungicide/bactericide appropriate for the verified crop and disease."]
        ),
        "prevention": [
            "Water soil directly to keep leaf surfaces dry.",
            "Rotate crops and clear fallen plant debris regularly.",
            "Inspect surrounding plants for early spread.",
        ],
    }


def get_all_display_names(class_names: List[str]) -> Dict[str, str]:
    """Map raw class folder names to clean human-readable labels."""
    return {cls: str(get_disease_info(cls)["display_name"]) for cls in class_names}
