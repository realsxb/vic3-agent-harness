# scripts/export_schemas.py
from vic3_agent.tools.schema_export import write_schema

if __name__ == "__main__":
    write_schema()
    print("wrote configs/tools.schema.json")
