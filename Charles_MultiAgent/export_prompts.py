from charles_modular.prompts import export_prompts_json

if __name__ == "__main__":
    out = export_prompts_json()
    print(f"Wrote {out}")
