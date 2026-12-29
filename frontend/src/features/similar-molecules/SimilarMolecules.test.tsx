import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SimilarMoleculesCard } from "./SimilarMoleculesCard";
import { aspirinResponse } from "../../test/fixtures/aspirin";

const rows = () => screen.getAllByRole("listitem").map(r => [
    r.querySelector(".similar-molecule-name")?.textContent,
    ...[...r.querySelectorAll(".similar-molecule-score")].map(s => s.textContent),
]);

const columnHeaders = () => [...document.querySelectorAll(".table-head > *")].map(h => [
    h.textContent,
    h.classList.contains("similar-molecules-column--active"),
]);

describe("SimilarMoleculesCard", () => {
    it("renders nothing without similar molecules", () => {
        const { container } = render(<SimilarMoleculesCard similarMolecules={[]}/>);
        expect(container).toBeEmptyDOMElement();
    });

    it("opens on the structural channel, showing both scores per row with Tanimoto highlighted", () => {
        render(<SimilarMoleculesCard similarMolecules={aspirinResponse.similar_compounds}/>);

        expect(screen.getByRole("tab", { name: "Structural" })).toHaveAttribute("aria-selected", "true");
        expect(columnHeaders()).toEqual([["Molecule", false], ["Tanimoto", true], ["Semantic", false]]);
        expect(rows()).toEqual([["C7H6O3", "0.88", "0.71"], ["C8H9NO2", "0.43", "0.51"]]);
        expect(screen.getByText("0.88")).toHaveAttribute("data-value", "0.88");
    });

    it("switches to the property channel, keeping both columns and highlighting Semantic", async () => {
        render(<SimilarMoleculesCard similarMolecules={aspirinResponse.similar_compounds}/>);
        await userEvent.click(screen.getByRole("tab", { name: "Property" }));

        expect(screen.getByRole("tab", { name: "Property" })).toHaveAttribute("aria-selected", "true");
        expect(screen.getByRole("tab", { name: "Structural" })).toHaveAttribute("aria-selected", "false");
        expect(columnHeaders()).toEqual([["Molecule", false], ["Tanimoto", false], ["Semantic", true]]);
        expect(rows()).toEqual([["C8H10N4O2", "0.12", "0.68"]]);
        expect(screen.getByText("Higher scores indicate closer matches.")).toBeInTheDocument();
    });

    it("dashes a channel that could not score a molecule, instead of animating a missing number", () => {
        const unscored = aspirinResponse.similar_compounds.map(c =>
            c.match_type === "semantic" ? c : { ...c, semantic_score: null });
        render(<SimilarMoleculesCard similarMolecules={unscored}/>);

        expect(rows()).toEqual([["C7H6O3", "0.88", "—"], ["C8H9NO2", "0.43", "—"]]);
        expect(screen.getAllByText("—")[0]).not.toHaveAttribute("data-value");
    });

    it("keeps one plain Score column when only one channel answered", () => {
        const singleChannel = aspirinResponse.similar_compounds
            .filter(c => c.match_type !== "semantic")
            .map(({ match_type: _match_type, ...rest }) => rest);
        render(<SimilarMoleculesCard similarMolecules={singleChannel}/>);

        expect(screen.queryByRole("tab")).not.toBeInTheDocument();
        expect(columnHeaders()).toEqual([["Molecule", false], ["Score", false]]);
        expect(rows()).toEqual([["C7H6O3", "0.88"], ["C8H9NO2", "0.43"]]);
    });
});
