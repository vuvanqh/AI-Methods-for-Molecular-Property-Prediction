import { Formula } from "../../components/common/MolecularFormula"

export type MoleculeScore = {
    value: number | null,
    active: boolean
}

type SimilarMoleculeItemProps = {
    molecular_formula: string,
    scores: MoleculeScore[]
}

export function SimilarMoleculeItem({molecular_formula, scores}: SimilarMoleculeItemProps){
    return <li className="similar-molecule-item">
        <div className="similar-molecule-name">
            <Formula formula={molecular_formula}/>
        </div>
        {scores.map((score, index) => (
            <div key={index}
                className={`similar-molecule-score${score.active ? "" : " similar-molecule-score--muted"}`}
                data-animate={score.value === null ? undefined : "count"}
                data-value={score.value ?? undefined}>
                {/* a channel that could not score this molecule: no stored embedding, or an unfingerprintable query */}
                {score.value ?? "—"}
            </div>
        ))}
    </li>
}
