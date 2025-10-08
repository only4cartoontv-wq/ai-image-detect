import os
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import json
import csv
from io import StringIO

Base = declarative_base()

class DetectionHistory(Base):
    """Model for storing AI detection history."""
    __tablename__ = 'detection_history'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    prediction = Column(Integer, nullable=False)
    confidence = Column(Float, nullable=False)
    is_ensemble = Column(Boolean, default=False)
    ensemble_details = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    image_size = Column(String(50), nullable=True)
    file_format = Column(String(20), nullable=True)

class DatabaseManager:
    """Manage database operations for detection history."""
    
    def __init__(self):
        self.database_url = os.getenv('DATABASE_URL')
        if not self.database_url:
            raise ValueError("DATABASE_URL environment variable not set")
        
        self.engine = create_engine(self.database_url)
        Base.metadata.create_all(self.engine)
        
        Session = sessionmaker(bind=self.engine)
        self.session = Session()
    
    def add_detection(self, filename, prediction, confidence, is_ensemble=False, 
                     ensemble_details=None, image_size=None, file_format=None):
        """Add a new detection result to the database."""
        try:
            detection = DetectionHistory(
                filename=filename,
                prediction=prediction,
                confidence=confidence,
                is_ensemble=is_ensemble,
                ensemble_details=json.dumps(ensemble_details) if ensemble_details else None,
                image_size=image_size,
                file_format=file_format
            )
            self.session.add(detection)
            self.session.commit()
            return detection.id
        except Exception as e:
            self.session.rollback()
            raise e
    
    def get_all_detections(self, limit=100):
        """Get all detection records, most recent first."""
        return self.session.query(DetectionHistory)\
            .order_by(DetectionHistory.timestamp.desc())\
            .limit(limit)\
            .all()
    
    def get_detection_by_id(self, detection_id):
        """Get a specific detection by ID."""
        return self.session.query(DetectionHistory)\
            .filter(DetectionHistory.id == detection_id)\
            .first()
    
    def get_statistics(self):
        """Get statistics about detections."""
        total = self.session.query(DetectionHistory).count()
        ai_generated = self.session.query(DetectionHistory)\
            .filter(DetectionHistory.prediction == 1)\
            .count()
        real = self.session.query(DetectionHistory)\
            .filter(DetectionHistory.prediction == 0)\
            .count()
        ensemble_count = self.session.query(DetectionHistory)\
            .filter(DetectionHistory.is_ensemble == True)\
            .count()
        
        return {
            'total': total,
            'ai_generated': ai_generated,
            'real': real,
            'ensemble_count': ensemble_count
        }
    
    def delete_detection(self, detection_id):
        """Delete a detection record."""
        try:
            detection = self.get_detection_by_id(detection_id)
            if detection:
                self.session.delete(detection)
                self.session.commit()
                return True
            return False
        except Exception as e:
            self.session.rollback()
            raise e
    
    def clear_all_history(self):
        """Clear all detection history."""
        try:
            self.session.query(DetectionHistory).delete()
            self.session.commit()
            return True
        except Exception as e:
            self.session.rollback()
            raise e
    
    def export_to_csv(self):
        """Export all detection history to CSV format."""
        detections = self.get_all_detections(limit=10000)
        
        output = StringIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow([
            'ID', 'Filename', 'Prediction', 'Confidence (%)', 
            'Method', 'Image Size', 'Format', 'Timestamp'
        ])
        
        # Write data
        for det in detections:
            writer.writerow([
                det.id,
                det.filename,
                'AI-Generated' if det.prediction == 1 else 'Real',
                f"{det.confidence * 100:.2f}",
                'Ensemble' if det.is_ensemble else 'Single Model',
                det.image_size or 'N/A',
                det.file_format or 'N/A',
                det.timestamp.strftime('%Y-%m-%d %H:%M:%S')
            ])
        
        return output.getvalue()
    
    def export_to_json(self):
        """Export all detection history to JSON format."""
        detections = self.get_all_detections(limit=10000)
        
        data = []
        for det in detections:
            entry = {
                'id': det.id,
                'filename': det.filename,
                'prediction': 'AI-Generated' if det.prediction == 1 else 'Real',
                'confidence': det.confidence * 100,
                'method': 'Ensemble' if det.is_ensemble else 'Single Model',
                'image_size': det.image_size,
                'format': det.file_format,
                'timestamp': det.timestamp.isoformat()
            }
            
            if det.is_ensemble and det.ensemble_details:
                try:
                    entry['ensemble_details'] = json.loads(det.ensemble_details)
                except:
                    pass
            
            data.append(entry)
        
        return json.dumps(data, indent=2)
