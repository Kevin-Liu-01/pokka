import { useSelect } from "@bgub/fig-headless/select";
import { usePopupPosition } from "@bgub/fig-headless/popup/position";

type SelectProps = {
  id: string;
  label: string;
  value: string;
  items: Record<string, string>;
  onChange: (value: string) => void;
};

export function Select({ id, label, value, items, onChange }: SelectProps) {
  const select = useSelect({
    id: id + "-field",
    value,
    onValueChange(next) {
      if (next !== null) onChange(next);
    },
  });
  const position = usePopupPosition({ open: select.open, collisionPadding: 8 });
  return (
    <>
      <button
        id={id + "-field-trigger"}
        type="button"
        class="trigger"
        mix={[select.trigger(), position.anchor()]}
        aria-label={label + ", " + items[value]}
      >
        <span>{items[value]}</span>
        <svg viewBox="0 0 20 20" aria-hidden="true">
          <path d="M5 8l5 5 5-5" />
        </svg>
      </button>
      <div class="choices" mix={[select.popup(), position.popup()]} aria-label={label}>
        {Object.entries(items).map(([key, text]) => (
          <div key={key} mix={select.option(key, { textValue: text })}>
            {text}
            {value === key && (
              <svg viewBox="0 0 20 20" aria-hidden="true">
                <path d="m4 10 4 4 8-9" />
              </svg>
            )}
          </div>
        ))}
      </div>
    </>
  );
}
