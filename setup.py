import os

# Create all necessary directories
directories = [
    'models',
    'models/saved',
    'utils',
    'assets',
    'data',
    'data/raw',
    'data/processed'
]

print("Creating directories...")
for directory in directories:
    try:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    except Exception as e:
        print(f"⚠️  Directory already exists: {directory}")

# Create __init__.py files
init_files = [
    'models/__init__.py',
    'utils/__init__.py'
]

print("\nCreating __init__.py files...")
for init_file in init_files:
    try:
        with open(init_file, 'w') as f:
            f.write("# This file makes the directory a Python package\n")
        print(f"✅ Created file: {init_file}")
    except Exception as e:
        print(f"⚠️  File already exists: {init_file}")

print("\n🎉 Setup complete! All directories and files created.")
print("\nNext steps:")
print("1. Install dependencies: pip install -r requirements.txt")
print("2. Run the app: streamlit run app.py")