interface Props {
  labels: string[];
  edgeTypes: string[];
  enabledLabels: Set<string>;
  enabledEdgeTypes: Set<string>;
  onLabelsChange: (labels: Set<string>) => void;
  onEdgeTypesChange: (types: Set<string>) => void;
  showLabels: boolean;
  onShowLabelsChange: (show: boolean) => void;
}

function toggle(set: Set<string>, value: string): Set<string> {
  const next = new Set(set);
  if (next.has(value)) next.delete(value);
  else next.add(value);
  return next;
}

export function FilterPanel(props: Props) {
  return (
    <div className="filters">
      <label className="check-row">
        <input type="checkbox" checked={props.showLabels} onChange={(e) => props.onShowLabelsChange(e.target.checked)} />
        Show labels
      </label>
      <h2>Node types</h2>
      {props.labels.map((label) => (
        <label className="check-row" key={label}>
          <input
            type="checkbox"
            checked={props.enabledLabels.has(label)}
            onChange={() => props.onLabelsChange(toggle(props.enabledLabels, label))}
          />
          {label}
        </label>
      ))}
      <h2>Edge types</h2>
      {props.edgeTypes.map((type) => (
        <label className="check-row" key={type}>
          <input
            type="checkbox"
            checked={props.enabledEdgeTypes.has(type)}
            onChange={() => props.onEdgeTypesChange(toggle(props.enabledEdgeTypes, type))}
          />
          {type}
        </label>
      ))}
    </div>
  );
}
