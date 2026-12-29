import { useState } from "react";
import { Metadata } from "../../components/common/Metadata";
import { SimilarMoleculeItem } from "./SimilarMoleculeItem";
import { Section } from "../../components/common/Section";
import type { SimilarCompound } from "../../types/molecule";
import "./SimilarMolecules.css";

type SimilarMoleculesCardProps = {
    similarMolecules: SimilarCompound[]
}

type Channel = "structural" | "property";

const round2 = (n: number) => Math.round(n * 100) / 100;
const score = (value: number | null | undefined) => value === null || value === undefined ? null : round2(value);

// everything the embedding channel did not contribute is a structural hit, "both" included:
// it is a fingerprint analogue that the embedding also ranked in its top k
const isStructural = (m: SimilarCompound) => m.match_type !== "semantic";

export function SimilarMoleculesCard({similarMolecules}: SimilarMoleculesCardProps) {
    const [channel, setChannel] = useState<Channel>("structural");

    if (!similarMolecules || similarMolecules.length===0)
        return null;

    const byChannel: Record<Channel, SimilarCompound[]> = {
        structural: similarMolecules.filter(isStructural),
        property: similarMolecules.filter(m => m.match_type === "semantic"),
    };
    // single-channel retrieval (fingerprint only, or a response without match_type) keeps one plain list
    const tabbed = byChannel.structural.length > 0 && byChannel.property.length > 0;
    const shown = tabbed ? byChannel[channel] : similarMolecules;

    // both channels score every neighbour, so each row shows both; the tab decides which one is emphasised
    const scoresOf = (m: SimilarCompound) => tabbed
        ? [
            { value: score(m.fingerprint_score), active: channel === "structural" },
            { value: score(m.semantic_score), active: channel === "property" },
        ]
        : [{ value: round2(m.similarity_score), active: true }];

    return <Section className={`similar-molecules-card card${tabbed ? " similar-molecules-card--dual" : ""}`}>
        <header className="similar-molecules-header card__header">
            Similar Molecules &amp; Evidence

            {tabbed &&
                <div className="similar-molecules-tabs" role="tablist" aria-label="Similarity channel">
                    {(["structural", "property"] as Channel[]).map(name => (
                        <button
                            key={name}
                            type="button"
                            role="tab"
                            id={`similar-molecules-tab-${name}`}
                            className="similar-molecules-tab"
                            aria-selected={channel === name}
                            aria-controls="similar-molecules-list"
                            onClick={() => setChannel(name)}
                        >
                            {name === "structural" ? "Structural" : "Property"}
                        </button>
                    ))}
                </div>
            }
        </header>

        <div className="table-head">
            <Metadata>Molecule</Metadata>
            {tabbed
                ? <>
                    <Metadata className={channel === "structural" ? "similar-molecules-column--active" : undefined}>Tanimoto</Metadata>
                    <Metadata className={channel === "property" ? "similar-molecules-column--active" : undefined}>Semantic</Metadata>
                </>
                : <Metadata>Score</Metadata>}
        </div>

        <ul
            key={channel}
            id="similar-molecules-list"
            className="similar-molecules-list"
            data-animate="stagger"
            role={tabbed ? "tabpanel" : undefined}
            aria-labelledby={tabbed ? `similar-molecules-tab-${channel}` : undefined}
        >
            {shown.map(m => (
                <SimilarMoleculeItem key={m.smiles} molecular_formula={m.molecular_formula || m.smiles} scores={scoresOf(m)}/>
            ))}
        </ul>

        <Metadata className="similar-molecules-footnote card__footer">
            Higher scores indicate closer matches.
        </Metadata>
    </Section>
}
