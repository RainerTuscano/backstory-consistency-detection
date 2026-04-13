"""
DataLoader: Load and preprocess dataset for backstory consistency detection.

Handles:
- CSV loading (train.csv, test.csv)
- Narrative text loading (from file or placeholder)
- Tokenization
- Noise backstory generation
"""

import csv
import os
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class Example:
    """Single dataset example."""
    id: int
    book_name: str
    character: str
    caption: str
    backstory: str
    label: Optional[str] = None  # 'consistent' or 'contradict', None for test
    narrative_text: Optional[str] = None


class DataLoader:
    """
    Load and manage dataset for backstory consistency detection.
    """
    
    def __init__(self, data_dir: str, narratives_dir: Optional[str] = None):
        """
        Args:
            data_dir: Directory containing train.csv and test.csv
            narratives_dir: Directory containing full narrative .txt files
        """
        self.data_dir = data_dir
        self.narratives_dir = narratives_dir
        
        # Cache for loaded narratives
        self._narrative_cache: Dict[str, str] = {}
    
    def load_train(self) -> List[Example]:
        """Load training examples."""
        return self._load_csv(os.path.join(self.data_dir, 'train.csv'), has_label=True)
    
    def load_test(self) -> List[Example]:
        """Load test examples."""
        return self._load_csv(os.path.join(self.data_dir, 'test.csv'), has_label=False)
    
    def _load_csv(self, path: str, has_label: bool) -> List[Example]:
        """
        Load examples from CSV file.
        
        Args:
            path: Path to CSV file
            has_label: Whether the CSV has a label column
            
        Returns:
            List of Example objects
        """
        examples = []
        
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                example = Example(
                    id=int(row['id']),
                    book_name=row['book_name'],
                    character=row['char'],
                    caption=row.get('caption', ''),
                    backstory=row['content'],
                    label=row.get('label') if has_label else None,
                )
                examples.append(example)
        
        return examples
    
    def load_narrative(self, book_name: str) -> str:
        """
        Load full narrative text for a book.
        
        Args:
            book_name: Name of the book
            
        Returns:
            Full narrative text
        """
        if book_name in self._narrative_cache:
            return self._narrative_cache[book_name]
        
        # Try multiple path variations
        search_dirs = [self.data_dir]
        if self.narratives_dir:
            search_dirs.insert(0, self.narratives_dir)
        
        # Search for matching file (case-insensitive)
        book_name_lower = book_name.lower()
        
        for search_dir in search_dirs:
            if not os.path.exists(search_dir):
                continue
            for filename in os.listdir(search_dir):
                if filename.endswith('.txt'):
                    # Check if filename matches book name (case-insensitive)
                    name_without_ext = filename[:-4].lower()
                    if (name_without_ext == book_name_lower or
                        name_without_ext.replace('_', ' ') == book_name_lower or
                        book_name_lower in name_without_ext):
                        path = os.path.join(search_dir, filename)
                        print(f"  Loading narrative from: {path}")
                        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                            narrative = f.read()
                        self._narrative_cache[book_name] = narrative
                        return narrative
        
        # Fallback to placeholder
        print(f"  Warning: Using placeholder for {book_name}")
        return self._get_placeholder_narrative(book_name)
    
    def _get_placeholder_narrative(self, book_name: str) -> str:
        """
        Return a placeholder narrative for testing.
        
        In production, this should load actual novel text.
        """
        placeholders = {
            'The Count of Monte Cristo': '''
            Edmond Dantès, a young and capable sailor, returns to Marseille to marry his fiancée 
            Mercédès. Falsely accused of treason by jealous rivals, he is imprisoned in the 
            Château d'If. After years of imprisonment, he meets the Abbé Faria, who becomes 
            his mentor and reveals the secret of a vast treasure on the island of Monte Cristo.
            Escaping after Faria's death, Dantès retrieves the treasure and reinvents himself 
            as the Count of Monte Cristo. He systematically orchestrates the downfall of those 
            who wronged him: Fernand Mondego, who stole Mercédès; Danglars, who wrote the 
            accusation; and Villefort, the prosecutor who buried the truth.
            ''' * 100,  # Repeat to simulate length
            
            'In Search of the Castaways': '''
            Lord Glenarvan discovers a message in a bottle from Captain Grant, shipwrecked 
            somewhere along the 37th parallel south. He embarks on an expedition with the 
            Captain's children, Mary and Robert Grant, to find their father. The journey 
            takes them across South America, Australia, and New Zealand.
            Along the way, they encounter many adventures and helpers, including the 
            geographer Jacques Paganel who accidentally boarded their ship, and various 
            guides and locals who assist their quest. They face natural disasters, hostile 
            encounters, and the challenges of traversing dangerous territories.
            ''' * 100,
        }
        
        return placeholders.get(book_name, 'Placeholder narrative text. ' * 1000)
    
    def get_labels(self, examples: List[Example]) -> List[int]:
        """
        Convert labels to binary integers.
        
        Args:
            examples: List of examples with labels
            
        Returns:
            List of binary labels (1=consistent, 0=contradict)
        """
        labels = []
        for ex in examples:
            if ex.label == 'consistent':
                labels.append(1)
            elif ex.label == 'contradict':
                labels.append(0)
            else:
                raise ValueError(f"Unknown label: {ex.label}")
        return labels
    
    def get_backstories(self, examples: List[Example]) -> List[str]:
        """Extract backstory texts from examples."""
        return [ex.backstory for ex in examples]
    
    def get_narratives(self, examples: List[Example]) -> List[str]:
        """Get narrative texts for examples."""
        narratives = []
        for ex in examples:
            if ex.narrative_text:
                narratives.append(ex.narrative_text)
            else:
                narratives.append(self.load_narrative(ex.book_name))
        return narratives


class SimpleTokenizer:
    """
    Simple character-level tokenizer for testing.
    
    In production, use a proper tokenizer like tiktoken or sentencepiece.
    """
    
    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
    
    def encode(self, text: str) -> List[int]:
        """Convert text to token indices."""
        return [ord(c) % self.vocab_size for c in text]
    
    def decode(self, tokens: List[int]) -> str:
        """Convert token indices to text."""
        return ''.join(chr(t) for t in tokens)


def create_noise_backstories(backstories: List[str], method: str = 'shuffle') -> List[str]:
    """
    Create noise control backstories.
    
    Args:
        backstories: Original backstory texts
        method: 'shuffle' (shuffle words) or 'random' (random text)
        
    Returns:
        List of noise backstory texts
    """
    import random
    
    noise = []
    
    for bs in backstories:
        if method == 'shuffle':
            # Shuffle words
            words = bs.split()
            random.shuffle(words)
            noise.append(' '.join(words))
        elif method == 'random':
            # Random permutation of characters
            chars = list(bs)
            random.shuffle(chars)
            noise.append(''.join(chars))
        else:
            raise ValueError(f"Unknown noise method: {method}")
    
    return noise
