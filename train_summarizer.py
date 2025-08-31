from summarizer import IncidentSummarizer
import os

def main():
    print("🚀 Initializing Incident Summarizer...")
    
    # Create models directory if it doesn't exist
    os.makedirs("models/incident_summarizer", exist_ok=True)
    
    # Initialize the summarizer
    summarizer = IncidentSummarizer()
    
    print("\n📚 Starting model training...")
    try:
        # Train the model using our dataset
        summarizer.train(
            csv_path='incident_summaries.csv',
            epochs=5,
            batch_size=2,  # Reduced batch size for better memory management
            save_path='models/incident_summarizer'
        )
        
        # Save the model after training
        print("\n💾 Saving the trained model...")
        summarizer.model.save_pretrained('models/incident_summarizer')
        summarizer.tokenizer.save_pretrained('models/incident_summarizer')
        
        print("\n🧪 Testing the model with a sample incident...")
        # Test the trained model with a sample incident
        test_incident = """
        Hi, I'm experiencing issues with my laptop. It's a Dell XPS 15, and for the past hour,
        I haven't been able to connect to any network - neither WiFi nor ethernet. I've tried
        restarting the laptop twice and checked that the WiFi is turned on. Other devices in
        my office are connecting fine to the network. Please help!
        """
        
        summary = summarizer.summarize(test_incident)
        
        print("\n📝 Original incident:")
        print(test_incident.strip())
        print("\n✨ Generated summary:")
        print(summary)
        
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        raise e

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
