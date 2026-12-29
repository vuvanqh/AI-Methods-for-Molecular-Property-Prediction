export function Source({index, source}: {index: number, source: string}) {
    return <div className="source">
        {source
            ? <a href={source} target="_blank" rel="noopener noreferrer">{index + 1}</a>
            : <span>{index + 1}</span>}
    </div>
}