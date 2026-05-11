import pathlib
from setuptools import setup, find_packages

HERE = pathlib.Path(__file__).parent
README = (HERE / 'README.md').read_text()

setup(
    name='osl-manual-ica',
    version='0.2.0',
    description=(
        'Manual ICA review with an interactive HTML page for osl-ephys / '
        'MNE-Python preprocessing pipelines.'
    ),
    long_description=README,
    long_description_content_type='text/markdown',
    author='Jingshuo Liu',
    license='Apache-2.0',
    url='https://github.com/',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Bio-Informatics',
    ],
    python_requires='>=3.8',
    packages=find_packages(),
    package_data={
        'osl_manual_ica': ['templates/*.html'],
    },
    include_package_data=True,
    install_requires=[
        # ica.py uses osl_ephys.utils.logger.log_or_print (a stable but
        # technically-private import). Pin a known-good floor; older
        # osl-ephys versions don't expose that module path.
        'numpy>=1.20',
        'scipy>=1.7',
        'matplotlib>=3.4',
        'mne>=1.0',
        'osl-ephys>=2.0',
    ],
    entry_points={
        'console_scripts': [
            'osl-ica-review = osl_manual_ica.review_server:main',
        ],
    },
)
