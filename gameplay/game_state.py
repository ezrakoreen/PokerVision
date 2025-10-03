import time
from typing import List, Dict, Optional, Tuple
from enum import Enum
from dataclasses import dataclass

class GameStage(Enum):
    """Enumeration of poker game stages"""
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"
    SHOWDOWN = "showdown"

@dataclass
class DetectedCard:
    """Represents a detected card with its detection time"""
    card_name: str
    confidence: float
    first_detected: float
    last_detected: float
    detection_count: int = 1
    total_detection_time: float = 0.0
    is_currently_visible: bool = True
    
    def update_detection(self, confidence: float, current_time: float):
        """Update detection stats when card is seen again"""
        self.confidence = max(self.confidence, confidence)
        
        # If card was not visible before, reset tracking
        if not self.is_currently_visible:
            self.first_detected = current_time
            self.is_currently_visible = True
        else:
            # Add time since last detection to total
            self.total_detection_time += (current_time - self.last_detected)
        
        self.last_detected = current_time
        self.detection_count += 1
    
    def mark_not_visible(self, current_time: float):
        """Mark card as not currently visible"""
        if self.is_currently_visible:
            # Add time since last detection to total
            self.total_detection_time += (current_time - self.last_detected)
            self.is_currently_visible = False
    
    def is_stable(self, min_detection_time: float = 1.5, current_time: float = None) -> bool:
        """Check if card has been detected for minimum required time total"""
        if current_time is None:
            current_time = time.time()
        
        # If currently visible, add time since last detection
        if self.is_currently_visible:
            current_total = self.total_detection_time + (current_time - self.last_detected)
        else:
            current_total = self.total_detection_time
            
        return current_total >= min_detection_time

class PokerGameState:
    """Manages the state of a poker game based on detected cards"""
    
    def __init__(self, min_detection_time: float = 1.5):
        self.min_detection_time = min_detection_time
        self.current_stage = GameStage.PREFLOP
        
        # Card tracking variables
        self.detected_cards: Dict[str, DetectedCard] = {}
        self.stable_cards: List[str] = []
        
        # Game state variables
        self.hole_cards: List[str] = []
        self.flop_cards: List[str] = []
        self.turn_card: Optional[str] = None
        self.river_card: Optional[str] = None
        
        # Timing variables
        self.last_update_time = time.time()
        
        # Game action variables
        self.pot_size: float = 0.0
        self.current_bet: float = 0.0
        self.player_stack: float = 1000.0  # Default starting stack
        self.opponent_stack: float = 1000.0
        self.position: str = "unknown"  # "early", "middle", "late", "blinds"
        self.action_on_me: bool = False
        
        # Betting round variables
        self.min_raise: float = 0.0
        self.call_amount: float = 0.0
        self.raise_amount: float = 0.0
        
        # Opponent information
        self.opponent_actions: List[str] = []
        self.opponent_bet_sizes: List[float] = []
        
    def update_detections(self, detected_objects: List[Dict]) -> bool:
        """
        Update game state based on new card detections
        
        Args:
            detected_objects: List of dicts with 'name', 'confidence' keys
            
        Returns:
            bool: True if game state changed, False otherwise
        """
        current_time = time.time()
        self.last_update_time = current_time
        
        # Get currently detected card names (excluding chips)
        currently_detected = set()
        
        # Track new detections
        for obj in detected_objects:
            card_name = obj.get('name', '')
            confidence = obj.get('confidence', 0.0)
            
            # Skip poker chips (white, red, green, blue, black)
            if card_name.lower() in ['white', 'red', 'green', 'blue', 'black']:
                continue
                
            currently_detected.add(card_name)
            
            if card_name in self.detected_cards:
                # Update existing detection
                self.detected_cards[card_name].update_detection(confidence, current_time)
            else:
                # New card detected
                self.detected_cards[card_name] = DetectedCard(
                    card_name=card_name,
                    confidence=confidence,
                    first_detected=current_time,
                    last_detected=current_time
                )
        
        # Mark cards that are no longer visible
        for card_name, card_data in self.detected_cards.items():
            if card_name not in currently_detected:
                card_data.mark_not_visible(current_time)
        
        # Check for stable cards (detected for min_detection_time total)
        stable_cards = []
        for card_name, card_data in self.detected_cards.items():
            if card_data.is_stable(self.min_detection_time, current_time):
                stable_cards.append(card_name)
        
        # Remove duplicates and maintain order
        stable_cards = list(dict.fromkeys(stable_cards))
        
        # Check if stable cards have changed
        if set(stable_cards) != set(self.stable_cards):
            self.stable_cards = stable_cards
            return self._update_game_stage()
        
        return False
    
    def _update_game_stage(self) -> bool:
        """Update game stage based on stable cards and return True if stage changed"""
        old_stage = self.current_stage
        
        # Always assign cards to stages when stable cards change
        self._assign_cards_to_stages()
        
        if len(self.stable_cards) >= 7:
            # River stage - 7 cards total (2 hole + 5 community)
            if self.current_stage != GameStage.RIVER:
                self.current_stage = GameStage.RIVER
        elif len(self.stable_cards) >= 6:
            # Turn stage - 6 cards total (2 hole + 4 community)
            if self.current_stage != GameStage.TURN:
                self.current_stage = GameStage.TURN
        elif len(self.stable_cards) >= 5:
            # Flop stage - 5 cards total (2 hole + 3 community)
            if self.current_stage != GameStage.FLOP:
                self.current_stage = GameStage.FLOP
        elif len(self.stable_cards) >= 2:
            # Preflop stage - 2 hole cards only
            if self.current_stage != GameStage.PREFLOP:
                self.current_stage = GameStage.PREFLOP
        
        return old_stage != self.current_stage
    
    def _assign_cards_to_stages(self):
        """Assign stable cards to appropriate game stages"""
        # Clear all assignments first
        self.hole_cards.clear()
        self.flop_cards.clear()
        self.turn_card = None
        self.river_card = None
        
        # Ensure we don't have duplicates in stable_cards
        unique_stable_cards = list(dict.fromkeys(self.stable_cards))
        
        if len(unique_stable_cards) >= 2:
            # First 2 cards are hole cards
            self.hole_cards = unique_stable_cards[:2]
        
        if len(unique_stable_cards) >= 5:
            # Cards 3, 4, 5 are flop (indices 2, 3, 4)
            self.flop_cards = unique_stable_cards[2:5]
        
        if len(unique_stable_cards) >= 6:
            # 6th card is turn (index 5)
            self.turn_card = unique_stable_cards[5]
        
        if len(unique_stable_cards) >= 7:
            # 7th card is river (index 6)
            self.river_card = unique_stable_cards[6]
    
    def get_board_cards(self) -> List[str]:
        """Get all community cards currently on the board"""
        board = []
        board.extend(self.flop_cards)
        if self.turn_card:
            board.append(self.turn_card)
        if self.river_card:
            board.append(self.river_card)
        return board
    
    def get_all_cards(self) -> List[str]:
        """Get all cards (hole + board)"""
        all_cards = []
        all_cards.extend(self.hole_cards)
        all_cards.extend(self.get_board_cards())
        return all_cards
    
    def reset_game(self):
        """Reset game state for a new hand"""
        self.detected_cards.clear()
        self.stable_cards.clear()
        self.hole_cards.clear()
        self.flop_cards.clear()
        self.turn_card = None
        self.river_card = None
        self.current_stage = GameStage.PREFLOP
        self.opponent_actions.clear()
        self.opponent_bet_sizes.clear()
        self.pot_size = 0.0
        self.current_bet = 0.0
        self.min_raise = 0.0
        self.call_amount = 0.0
        self.raise_amount = 0.0
        self.action_on_me = False
    
    def set_betting_info(self, pot_size: float, current_bet: float, 
                        min_raise: float, call_amount: float):
        """Update betting information"""
        self.pot_size = pot_size
        self.current_bet = current_bet
        self.min_raise = min_raise
        self.call_amount = call_amount
        self.raise_amount = call_amount + min_raise
    
    def set_position(self, position: str):
        """Set player position"""
        self.position = position
    
    def set_action_on_me(self, action_on_me: bool):
        """Set whether action is on the player"""
        self.action_on_me = action_on_me
    
    def add_opponent_action(self, action: str, bet_size: float = 0.0):
        """Record opponent action"""
        self.opponent_actions.append(action)
        if bet_size > 0:
            self.opponent_bet_sizes.append(bet_size)
    
    def get_game_summary(self) -> Dict:
        """Get a summary of the current game state"""
        return {
            'stage': self.current_stage.value,
            'hole_cards': self.hole_cards,
            'board_cards': self.get_board_cards(),
            'pot_size': self.pot_size,
            'current_bet': self.current_bet,
            'call_amount': self.call_amount,
            'min_raise': self.min_raise,
            'position': self.position,
            'action_on_me': self.action_on_me,
            'player_stack': self.player_stack,
            'opponent_stack': self.opponent_stack,
            'opponent_actions': self.opponent_actions,
            'stable_cards': self.stable_cards,
            'detection_count': len(self.detected_cards)
        }
    
    def __str__(self) -> str:
        """String representation of game state"""
        summary = self.get_game_summary()
        return f"""
Poker Game State:
Stage: {summary['stage']}
Hole Cards: {summary['hole_cards']}
Board: {summary['board_cards']}
Pot: ${summary['pot_size']:.2f}
Current Bet: ${summary['current_bet']:.2f}
Call Amount: ${summary['call_amount']:.2f}
Position: {summary['position']}
Action on me: {summary['action_on_me']}
Stable Cards: {summary['stable_cards']}
"""

# Global game state instance
game_state = PokerGameState()
