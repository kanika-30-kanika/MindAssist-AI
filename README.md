# CGC AI Triage and Referral System

An AI-driven support system designed to help CGC students by assessing their distress levels and providing appropriate resources and interventions.

## Features

- **AI-Powered Triage**: Classifies student distress levels from text input
- **Personalized Responses**: Generates therapeutic micro-interventions
- **Resource Referral**: Connects students with appropriate campus resources
- **Ethical Safeguards**: Built-in bias mitigation and human handoff protocols

## Installation

1. Clone this repository:
   ```bash
   git clone [repository-url]
   cd windsurf-project
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the NLTK data (for text processing):
   ```python
   python -c "import nltk; nltk.download('punkt')"
   ```

## Usage

1. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

2. Open your web browser and navigate to the URL provided in the terminal (usually http://localhost:8501)

3. Enter your thoughts or feelings in the text area and click "Get Support"

## System Architecture

- **Frontend**: Streamlit web interface
- **Backend**: Python with Transformers library for NLP
- **Model**: BERT-based text classification (fine-tuned for mental health context)
- **Data**: Synthetic training data with four distress levels

## Ethical Considerations

Please review the [ETHICAL_FRAMEWORK.md](ETHICAL_FRAMEWORK.md) for detailed information about:
- Bias mitigation strategies
- Human handoff protocols
- Privacy and data protection
- Legal compliance

## Development

### Data Collection

To generate more training data or customize responses:
1. Update `interventions.json` with new therapeutic exercises
2. Modify `resources.json` to reflect current campus resources

### Model Training

To retrain the model with new data:
1. Prepare your labeled dataset
2. Run the training script (see `train_model.py` - to be implemented)
3. Update the model path in `app.py`

## Testing

Run the test suite with:
```bash
pytest tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a new Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Support

For technical issues, please open an issue in the repository.
For mental health emergencies, please contact your local emergency services.
