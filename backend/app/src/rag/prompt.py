"""Turns a predict_properties() result into the LLM prompt for the scientific interpretation."""

INSTRUCTIONS = (
    "Write a short scientific interpretation (at most 200 words) of the molecule below for a chemist. "
    "Use only the facts given here. Describe the toxicity and metabolism profile implied by the predictions, "
    "naming the endpoints predicted positive, and relate it to the similar known compounds, citing them by SMILES. "
    "The predictions come from a graph neural network: present them as model estimates, not experimental results."
)


def prediction_lines(analysis: dict) -> dict[str, str]:
    """Task -> line, most likely positive first."""
    probabilities = analysis["properties_xai_data"]["probabilities"]
    predictions = analysis["properties_xai_data"]["predictions"]
    return {
        task: f"{task}: {'positive' if predictions[task] else 'negative'} (p={p:.2f})"
        for task, p in sorted(probabilities.items(), key=lambda item: -item[1])
    }


def similar_compound_lines(analysis: dict) -> list[str]:
    return [
        f"{c['smiles']} (similarity {c['similarity_score']:.2f}; {', '.join(c['sources']) or 'no source'})"
        for c in analysis["similar_compounds"]
    ]


def build_prompt(analysis: dict) -> str:
    m = analysis["molecule"]
    return "\n".join(
        [
            INSTRUCTIONS,
            "",
            f"Molecule: {m['smiles']} ({m['formula']}, {m['molar_mass']:.1f} g/mol)",
            "",
            "Predicted properties (GNN):",
            *prediction_lines(analysis).values(),
            "",
            "Structurally similar known compounds:",
            *(similar_compound_lines(analysis) or ["none found"]),
        ]
    )
