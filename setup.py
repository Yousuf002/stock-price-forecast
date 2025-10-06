"""
===============================================================================
ASSIGNMENT COMPONENT: Automated Setup and Installation
===============================================================================
This script automates the setup process for the forecasting application
Assignment Section 3: Ensure application can run with minimal setup
Usage: python setup.py
===============================================================================
"""

import os
import sys
import subprocess
import platform

#venv\Scripts\activate
def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(text.center(80))
    print("="*80 + "\n")


def print_step(step_num, text):
    """Print step information"""
    print(f"\n[Step {step_num}] {text}")
    print("-" * 80)


def check_python_version():
    """
    Check if Python version meets requirements
    Assignment Section 3: Verify environment compatibility
    """
    print_step(1, "Checking Python Version")
    
    version = sys.version_info
    print(f"Current Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ ERROR: Python 3.8 or higher is required!")
        print("Please upgrade Python and try again.")
        return False
    
    print("✅ Python version is compatible")
    return True


def create_virtual_environment():
    """
    Create Python virtual environment
    Assignment Section 3: Isolated environment for dependencies
    """
    print_step(2, "Creating Virtual Environment")
    
    venv_path = 'venv'
    
    if os.path.exists(venv_path):
        print(f"Virtual environment already exists at: {venv_path}")
        response = input("Do you want to recreate it? (y/n): ").lower()
        if response == 'y':
            import shutil
            print("Removing existing virtual environment...")
            shutil.rmtree(venv_path)
        else:
            print("Using existing virtual environment")
            return True
    
    try:
        print("Creating virtual environment...")
        subprocess.run([sys.executable, '-m', 'venv', venv_path], check=True)
        print("✅ Virtual environment created successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to create virtual environment: {e}")
        return False


def get_pip_command():
    """Get the pip command based on OS and venv activation"""
    if platform.system() == 'Windows':
        return os.path.join('venv', 'Scripts', 'pip.exe')
    else:
        return os.path.join('venv', 'bin', 'pip')


def get_python_command():
    """Get the python command based on OS and venv activation"""
    if platform.system() == 'Windows':
        return os.path.join('venv', 'Scripts', 'python.exe')
    else:
        return os.path.join('venv', 'bin', 'python')


def install_dependencies():
    """
    Install required Python packages
    Assignment Section 3: Install all dependencies from requirements.txt
    """
    print_step(3, "Installing Dependencies")
    
    if not os.path.exists('requirements.txt'):
        print("❌ requirements.txt not found!")
        print("Creating requirements.txt...")
        create_requirements_file()
    
    pip_cmd = get_pip_command()
    
    try:
        print("Upgrading pip...")
        subprocess.run([pip_cmd, 'install', '--upgrade', 'pip'], check=True)
        
        print("\nInstalling dependencies from requirements.txt...")
        print("This may take 5-10 minutes, especially for TensorFlow...")
        subprocess.run([pip_cmd, 'install', '-r', 'requirements.txt'], check=True)
        
        print("✅ All dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        print("\nTrying to install core dependencies individually...")
        return install_core_dependencies()


def install_core_dependencies():
    """Install core dependencies one by one"""
    pip_cmd = get_pip_command()
    
    core_packages = [
        'Flask',
        'pandas',
        'numpy',
        'scikit-learn',
        'yfinance'
    ]
    
    for package in core_packages:
        try:
            print(f"Installing {package}...")
            subprocess.run([pip_cmd, 'install', package], check=True)
        except subprocess.CalledProcessError:
            print(f"⚠️  Warning: Failed to install {package}")
    
    # Try to install TensorFlow
    try:
        print("Installing TensorFlow (this may take a while)...")
        subprocess.run([pip_cmd, 'install', 'tensorflow'], check=True)
    except subprocess.CalledProcessError:
        print("⚠️  Warning: TensorFlow installation failed")
        print("The application will work with ARIMA only")
    
    return True


def create_requirements_file():
    """Create requirements.txt if it doesn't exist"""
    requirements_content = """Flask
pandas
numpy
statsmodels
scipy
tensorflow
keras
scikit-learn
yfinance
plotly
python-dateutil
pytz
pytest
"""
    
    with open('requirements.txt', 'w') as f:
        f.write(requirements_content)
    
    print("✅ requirements.txt created")


def create_directories():
    """
    Create necessary directories
    Assignment Section 3: Application structure setup
    """
    print_step(4, "Creating Directory Structure")
    
    directories = [
        'templates',
        'static',
        'data',
        'logs'
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ Created: {directory}/")
        else:
            print(f"✓ Already exists: {directory}/")


def initialize_database():
    """
    Initialize the database
    Assignment Section 2.2: Database setup
    """
    print_step(5, "Initializing Database")
    
    try:
        from database import Database
        
        db = Database()
        db.initialize_database()
        print("✅ Database initialized successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to initialize database: {e}")
        return False


def run_tests():
    """
    Run application tests
    Assignment Section 3: Verify installation with tests
    """
    print_step(6, "Running Tests (Optional)")
    
    response = input("Do you want to run tests to verify installation? (y/n): ").lower()
    
    if response != 'y':
        print("Skipping tests...")
        return True
    
    python_cmd = get_python_command()
    
    try:
        print("\nRunning unit tests...")
        subprocess.run([python_cmd, 'run_tests.py'], check=True)
        print("✅ All tests passed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"⚠️  Some tests failed: {e}")
        print("The application should still work, but there may be issues")
        return False
    except FileNotFoundError:
        print("⚠️  Test file not found, skipping tests")
        return True


def create_sample_env_file():
    """Create sample .env file for configuration"""
    print_step(7, "Creating Configuration Files")
    
    env_content = """# Forecasting Application Configuration
# Copy this file to .env and customize as needed

# Flask Configuration
FLASK_ENV=development
SECRET_KEY=your-secret-key-here

# Database Configuration
DATABASE_PATH=forecasting.db

# Logging
LOG_LEVEL=INFO
"""
    
    if not os.path.exists('.env.example'):
        with open('.env.example', 'w') as f:
            f.write(env_content)
        print("✅ Created .env.example file")
    else:
        print("✓ .env.example already exists")


def print_next_steps():
    """Print instructions for running the application"""
    print_header("Setup Complete! 🎉")
    
    print("Next Steps:")
    print("\n1. Activate the virtual environment:")
    
    if platform.system() == 'Windows':
        print("   venv\\Scripts\\activate")
    else:
        print("   source venv/bin/activate")
    
    print("\n2. Run the application:")
    print("   python app.py")
    
    print("\n3. Open your browser and navigate to:")
    print("   http://localhost:5000")
    
    print("\n" + "="*80)
    print("Optional Commands:")
    print("-" * 80)
    print("Run tests:         python run_tests.py")
    print("View help:         python app.py --help")
    print("Build Docker:      docker build -t forecasting-app .")
    print("Run Docker:        docker run -p 5000:5000 forecasting-app")
    print("="*80 + "\n")


def main():
    """
    Main setup function
    Assignment Section 3: Complete automated setup
    """
    print_header("Forecasting Application - Automated Setup")
    print("This script will set up the application environment")
    print("Estimated time: 5-10 minutes")
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create virtual environment
    if not create_virtual_environment():
        print("\n⚠️  Failed to create virtual environment")
        response = input("Continue anyway? (y/n): ").lower()
        if response != 'y':
            sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\n⚠️  Some dependencies failed to install")
        response = input("Continue anyway? (y/n): ").lower()
        if response != 'y':
            sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Initialize database
    # Note: This requires activating venv first, so we'll skip for now
    print_step(5, "Database Initialization")
    print("Database will be initialized when you first run the application")
    print("✓ Skipping for now")
    
    # Create configuration files
    create_sample_env_file()
    
    # Run tests (optional)
    # run_tests()
    
    # Print next steps
    print_next_steps()
    
    print("Setup completed successfully!")
    print("If you encounter any issues, please refer to README.md")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Setup failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)